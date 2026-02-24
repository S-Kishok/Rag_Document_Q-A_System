RAG Document Q and A System

This project implements a Retrieval Augmented Generation (RAG) based chatbot that answers questions from PDF documents. It retrieves relevant document chunks using semantic search and generates context-aware responses using a language model.

Overview

The system follows a standard RAG pipeline:

Load PDF documents

Split text into chunks

Generate embeddings

Store in a vector database (ChromaDB)

Retrieve relevant context

Generate answers using an LLM

Tech Stack

Python, LangChain, Sentence Transformers, ChromaDB, HuggingFace Embeddings

Project Structure

RAG_PDF_Chatbot/
src/
data/
db/
requirements.txt

Run the Project

uv pip install -r requirements.txt
python src/main.py

Purpose

This project demonstrates practical implementation of RAG architecture to improve answer accuracy and reduce hallucination in LLM-based systems.

Author
Kishok S
