
from pathlib import Path
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="ACL-TSG API",
    description="Adaptive Conflict-Aware Logic-Guided Time-Series Generator",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("storage/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 500 * 1024 * 1024


@app.get("/")
def root():
    return {
        "application": "ACL-TSG",
        "status": "running",
        "message": "Backend API is operational",
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "ACL-TSG Backend",
    }


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    filename = file.filename or ""

    if Path(filename).suffix.lower() not in [".csv", ".tsv"]:
        raise HTTPException(
            status_code=400,
            detail="Only CSV and TSV files are supported.",
        )

    saved_path = UPLOAD_DIR / (
        f"{uuid4().hex}_{Path(filename).name}"
    )

    total_size = 0

    try:
        with saved_path.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 500 MB limit.",
                    )

                output.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        separator = (
            "\t"
            if saved_path.suffix.lower() == ".tsv"
            else ","
        )

        df = pd.read_csv(saved_path, sep=separator)

        if df.empty or len(df.columns) == 0:
            raise HTTPException(
                status_code=400,
                detail="The dataset contains no data.",
            )

        missing = int(df.isna().sum().sum())

        preview = df.head(5).astype(object)
        preview = preview.where(pd.notna(preview), None)

        return {
            "status": "success",
            "filename": filename,
            "rows": int(len(df)),
            "columns_count": int(len(df.columns)),
            "columns": df.columns.tolist(),
            "missing_values": missing,
            "missing_percentage": round(
                float(missing / df.size * 100), 2
            ),
            "preview": preview.to_dict(orient="records"),
            "stored_file": saved_path.name,
        }

    except HTTPException:
        saved_path.unlink(missing_ok=True)
        raise

    except Exception as error:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=f"Could not process dataset: {error}",
        )

    finally:
        await file.close()
