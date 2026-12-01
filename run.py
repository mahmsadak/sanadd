"""Launch script for the RESQ AI Disaster Assessment & Emergency Response Platform."""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=False)
