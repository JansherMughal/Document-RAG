import os
import shutil
import chainlit as cl
from loader import load_pdf
from splitter import get_text_splitter, split_documents
from vectorstore import get_vectorstore, load_vectorstore
from pipeline import get_rag_chain

# Directory for the vector database
persist_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")

async def setup_session():
    """Inner session setup to handle initial upload or loading."""
    if not os.path.exists(persist_dir) or not os.listdir(persist_dir):
        # If no DB exists, ask the user to upload the handbook
        files = await cl.AskFileMessage(
            content="Please upload the Handbook PDF to begin:",
            accept=["application/pdf"],
            max_size_mb=20,
            timeout=600
        ).send()
        
        if files:
            file = files[0]
            msg = cl.Message(content=f"🔄 Ingesting {file.name}...")
            await msg.send()
            
            # Load and process the uploaded PDF
            documents = load_pdf(file.path)
            for doc in documents:
                doc.metadata["source"] = file.name
                
            splitter = get_text_splitter()
            chunks = split_documents(documents, splitter)
            
            vectorstore = await cl.make_async(get_vectorstore)(chunks, persist_directory=persist_dir)
            
            msg.content = f"✅ {file.name} ingested successfully!"
            await msg.update()
        else:
            await cl.Message(content="❌ No file uploaded.").send()
            return

    vectorstore = load_vectorstore(persist_directory=persist_dir)
    chain = get_rag_chain(vectorstore)
    cl.user_session.set("chain", chain)
    await cl.Message(content="Employee Handbook RAG is ready! Ask me anything.").send()

@cl.on_chat_start
async def start():
    """Starts the chat session and offers a Restart button."""
    await cl.Message(
        content="Welcome to Employee Handbook RAG!",
        actions=[
            cl.Action(name="restart", value="restart", label="🔄 Restart & Upload New PDF", payload={})
        ]
    ).send()
    await setup_session()

@cl.action_callback("restart")
async def on_restart(action):
    """Clears the DB and restarts."""
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
    await cl.Message(content="Database cleared. Starting fresh...").send()
    await setup_session()

@cl.on_message
async def main(message: cl.Message):
    """Processes user questions about the handbook."""
    chain = cl.user_session.get("chain")
    if not chain:
        await cl.Message(content="❌ System not initialized.").send()
        return
        
    # We call the chain directly without the LangchainCallbackHandler 
    # to avoid the "TracerException" often caused by Gemini's current LangChain integration.
    res = await cl.make_async(chain.invoke)(message.content)
    await cl.Message(content=res).send()
