RAG-based Event Summarization:

This repository contains the implementation of a Retrieval-Augmented Generation (RAG) system designed for event summarization, particularly in the context of geopolitical analysis. The system integrates Dense Passage Retrieval (DPR) with the generative capabilities of GPT-4 to produce contextually rich and accurate summaries. This approach significantly outperforms traditional Large Language Model (LLM)-based systems, such as MIRAI, that rely on keyword-based retrieval methods like BM25.

Project Overview:

In this project, we explore how the RAG framework enhances the summarization of international events compared to traditional keyword-based systems. The project includes various experiments that compare retrieval models (DPR, SBERT, BM25) and generative models (GPT-4, GPT-3.5), with DPR-GPT-4 emerging as the most effective configuration.

Key Components:
Baseline_Model.ipynb: Contains the traditional BM25-based approach using GPT-3.5.
DPR_GPT_3_5.ipynb: Implements the Dense Passage Retrieval with GPT-3.5.
DPR_GPT_4.ipynb: Implements the Dense Passage Retrieval with GPT-4.
Proposed_RAG.ipynb: The main notebook implementing the proposed RAG-based event summarization.
SBERT_GPT_3_5.ipynb: Implements SBERT with GPT-3.5.
SBERT_GPT_4.ipynb: Implements SBERT with GPT-4.
Results
The RAG-based system using DPR and GPT-4 has shown superior performance across multiple metrics such as Cosine Similarity, BLEU, and ROUGE, indicating its effectiveness in generating accurate and contextually rich summaries.

Dataset
The dataset used for this project is derived from the GDELT database, which tracks global events. Due to size constraints, the dataset is hosted on Google Drive and can be accessed via the following link:

Google Drive Dataset : https://drive.google.com/file/d/1q8ws-MzdIkQ2dbBza-F6D2U9_Up5tvG0/view?usp=drive_link

You can also refer directly to the GDELT database for additional data and resources.
The auxilliary data used along with CAMEO code relations refered are also attached in the Database folder

This project was developed as part of a dissertation submitted to the University of Glasgow. Special thanks to Dr. Zaiqiao Meng for his invaluable guidance and support.
