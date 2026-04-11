# Web App

## Description

This folder contains a minimal WebApp that provides an interface to visualize the final project result.

The user can ask a question (about migration!) and receive an answer. Upon request, the user may visualize the text used context to answer their question (by clicking the 'Show context' button).

---

## Structure

- `main.py`  
  This file contains the FastAPI backend exposing an `/ask` endpoint that runs the RAG pipeline and returns the generated answer and its context.

- `index.html`  
  This file contains a minimalistic frontend user interface.

- `style.css`  
  This file contains the minimalistic styling for the WebApp.

---

## Running the Web App

From the project root:

```bash
poetry run uvicorn webapp.main:app --reload
```

And then open the `index.html` file.

---

## References
- [FastAPI tutorial](https://www.youtube.com/watch?v=iWS9ogMPOI0)
