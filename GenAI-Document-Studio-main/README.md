# GenAI Document Studio

## 🚀 Live Demo

🔗 https://genaidocumentstudio-bygo92pzclkr9ewqu42vqu.streamlit.app

GenAI Document Studio is a modern document question answering application built with Streamlit, OpenRouter, and LangSmith. It allows users to upload documents, process them using multiple chunking strategies, retrieve relevant context from indexed content, and ask grounded follow up questions through a polished AI workspace.

## Project Summary

This project was built as a recruiter ready GenAI application that demonstrates document ingestion, chunk based retrieval, grounded answering, and observability through LangSmith tracing. It is designed to feel like a premium document intelligence workspace rather than a simple classroom demo.

The application supports PDF, TXT, and Markdown files. After upload, documents are parsed, chunked, indexed, and made searchable. User questions are answered using retrieved context from the uploaded content, and the retrieval plus generation workflow is traced through LangSmith.

## Core Features

The app supports document upload for PDF, TXT, and Markdown files.

It provides multiple chunking strategies including recursive, sentence, paragraph, fixed size, and sliding window chunking.

It performs retrieval on indexed document chunks and answers questions only from the retrieved context.

It supports follow up style interaction by using recent conversation context.

It shows retrieved evidence so users can understand where the answer came from.

It integrates LangSmith tracing for monitoring retrieval and LLM runs.

It uses a modern dark UI designed as a premium AI workspace.

## Tech Stack

Streamlit is used for the application interface.

OpenRouter is used as the LLM provider through OpenAI compatible client calls.

LangSmith is used for tracing and observability.

PyPDF is used for PDF text extraction.

LangChain Core is used for document objects and pipeline structure.

Python Dotenv is used for local environment variable loading.

## Project Structure

```text
GenAI_Document_Studio/
├── app.py
├── chunking.py
├── config.py
├── loaders.py
├── retrieval.py
├── tracing.py
├── requirements.txt
├── .env.example
└── .gitignore
