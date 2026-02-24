from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


def build_qa_chain(vectorstore):

    retriever = vectorstore.as_retriever()

    llm = ChatOllama(
        model="phi3",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template(
        """Answer the question based only on the context.

<context>
{context}
</context>

Question: {input}
"""
    )

    document_chain = create_stuff_documents_chain(llm, prompt)
    qa_chain = create_retrieval_chain(retriever, document_chain)

    return qa_chain
