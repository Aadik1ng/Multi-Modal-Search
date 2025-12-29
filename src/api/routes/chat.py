"""
Chat endpoint for the fashion search API.
Handles text, image, and multimodal queries.
"""

from typing import Optional, List
import json

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel

from src.ingestion.schemas import ProductResult, ChatResponse
from src.api.main import get_planner, get_retriever, get_responder


router = APIRouter()


class DebugInfo(BaseModel):
    """Debug information about the search."""
    intermediate_queries: List[str]
    weights: dict
    reasoning: Optional[str] = None


class ChatResponseWithDebug(BaseModel):
    """Extended response with debug information."""
    assistant_message: str
    results: List[ProductResult]
    debug: Optional[DebugInfo] = None


@router.post("/chat", response_model=ChatResponseWithDebug)
async def chat(
    message: str = Form(""),
    image: Optional[UploadFile] = File(None),
    chat_history: Optional[str] = Form(None),
    include_debug: bool = Form(True)
):
    """
    Process a chat message with optional image upload.
    
    Args:
        message: User's text query
        image: Optional uploaded image file
        chat_history: JSON string of previous chat messages
        include_debug: Whether to include debug information
        
    Returns:
        ChatResponse with assistant message and results
    """
    # Validate input
    if not message and not image:
        raise HTTPException(
            status_code=400,
            detail="Please provide a message or upload an image"
        )
    
    # Parse chat history if provided
    history = None
    if chat_history:
        try:
            history = json.loads(chat_history)
        except json.JSONDecodeError:
            pass  # Ignore invalid history
    
    # Get agents
    planner = get_planner()
    retriever = get_retriever()
    responder = get_responder()
    
    # Read image bytes if provided
    image_bytes = None
    if image:
        image_bytes = await image.read()
    
    # Step 1: Plan the query
    plan = await planner.plan(
        user_query=message,
        has_image=image is not None,
        chat_history=history
    )
    
    # Step 2: Retrieve results
    results = await retriever.retrieve(
        plan=plan,
        query_text=message,
        query_image=image_bytes
    )
    
    # Step 3: Generate response
    answer = await responder.respond(
        user_query=message,
        results=results,
        has_image=image is not None
    )
    
    # Build response
    response = ChatResponseWithDebug(
        assistant_message=answer,
        results=results
    )
    
    if include_debug:
        response.debug = DebugInfo(
            intermediate_queries=plan.refined_queries,
            weights=plan.modality_weights
        )
    
    return response


@router.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@router.get("/stats")
async def stats():
    """Get system statistics."""
    from src.api.main import get_nosql
    
    nosql = get_nosql()
    count = await nosql.count()
    
    return {
        "total_products": count,
        "status": "ready" if count > 0 else "empty"
    }
