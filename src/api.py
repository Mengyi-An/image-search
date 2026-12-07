"""
A web API for the image search, built with FastAPI.

    GET  /health                  -> is the server ready?
    GET  /search/text?q=...&k=5   -> text -> images
    POST /search/image            -> uploaded image -> similar images
    GET  /images/{file_name}      -> the image file itself

The CLIP model and the 5000 gallery vectors are loaded once when the server starts,
not on every request.

Usage:
    uvicorn src.api:app --reload
    then open http://127.0.0.1:8000/docs to try every endpoint in the browser
"""

import io
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from src.data import load_captions
from src.model import load_model
from src.search import load_gallery, search_by_text, search_by_image

max_k = 50

# everything loaded at startup, shared by all requests
state = {}


@asynccontextmanager
async def lifespan(app):
    """
    function: code before `yield` runs once when the server starts,
    code after `yield` runs once when it stops
    """
    items = load_captions()
    gallery, image_mean, text_mean = load_gallery()
    model, processor = load_model()

    # file name -> full path, used by /images/{file_name}
    image_paths = {}
    for item in items:
        file_name = os.path.basename(item["path"])
        image_paths[file_name] = item["path"]

    state["items"] = items
    state["gallery"] = gallery
    state["image_mean"] = image_mean
    state["text_mean"] = text_mean
    state["model"] = model
    state["processor"] = processor
    state["image_paths"] = image_paths
    yield
    state.clear()


app = FastAPI(title="CLIP Image Search", lifespan=lifespan)


def build_results(indices, scores):
    """
    function: convert the search output into a list that can be sent as JSON

    output: [{"rank": 1, "file_name": "000000397133.jpg", "score": 0.312,
              "caption": "A man is in a kitchen making pizzas.",
              "image_url": "/images/000000397133.jpg"}, ...]
    """
    items = state["items"]
    results = []
    for rank in range(len(indices)):
        index = int(indices[rank])
        file_name = os.path.basename(items[index]["path"])
        result = {
            "rank": rank + 1,
            "file_name": file_name,
            "score": round(float(scores[rank]), 4),   # numpy float -> python float for JSON
            "caption": items[index]["captions"][0],
            "image_url": f"/images/{file_name}",
        }
        results.append(result)
    return results


@app.get("/health")
def health():
    return {"status": "ok", "gallery_size": len(state["items"])}


@app.get("/search/text")
def search_text(
    q: str = Query(description="what to search for, e.g. 'a dog on the beach'"),
    k: int = Query(default=10, ge=1, le=max_k, description="number of images to return"),
):
    query = q.strip() # remove blank space
    if query == "":
        raise HTTPException(status_code=400, detail="Query text is empty.")

    indices, scores = search_by_text(
        query, state["model"], state["processor"], state["gallery"], state["text_mean"], k
    )
    results = build_results(indices, scores)
    return {"query": query, "k": k, "results": results}


@app.post("/search/image")
async def search_image(
    file: UploadFile = File(description="an image file (jpg, png, ...)"),
    k: int = Query(default=10, ge=1, le=max_k, description="number of images to return"),
):
    data = await file.read()
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # anything PIL cannot open is not an image
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Uploaded file is not an image.")

    indices, scores = search_by_image(
        image, state["model"], state["processor"], state["gallery"], state["image_mean"], k
    )
    results = build_results(indices, scores)
    return {"file_name": file.filename, "k": k, "results": results}


@app.get("/images/{file_name}")
def get_image(file_name: str):
    # only names from the gallery are allowed, so no other file on disk can be read
    image_paths = state["image_paths"]
    if file_name not in image_paths:
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(image_paths[file_name], media_type="image/jpeg")
