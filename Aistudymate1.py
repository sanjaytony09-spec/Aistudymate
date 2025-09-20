import streamlit as st
import fitz # This is my PuMyPDF library
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import pickle
import os
from typing import List, Dict
import tempfile
import io

# Page configuration
st.set_page_config(
    page_title="AI Study Mate",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .feature-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        margin: 1rem 0;
        border-left: 4px solid #667eea;
    }
    
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        animation: fadeIn 0.5s;
    }
    
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    
    .bot-message {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
    
    @keyframes fadeIn {
        from {opacity: 0; transform: translateY(10px);}
        to {opacity: 1; transform: translateY(0);}
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    .metric-card {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'tokenizer' not in st.session_state:
    st.session_state.tokenizer = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'document_embeddings' not in st.session_state:
    st.session_state.document_embeddings = None
if 'document_chunks' not in st.session_state:
    st.session_state.document_chunks = []
if 'quiz_questions' not in st.session_state:
    st.session_state.quiz_questions = []
if 'study_notes' not in st.session_state:
    st.session_state.study_notes = []

@st.cache_resource
def load_model():
    """Load the IBM Granite model and tokenizer"""
    try:
        with st.spinner("Loading IBM Granite model... This may take a few minutes."):
            tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3.3-2b-instruct")
            model = AutoModelForCausalLM.from_pretrained(
                "ibm-granite/granite-3.3-2b-instruct",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            return model, tokenizer
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

def generate_response(messages: List[Dict], max_tokens: int = 200):
    """Generate response using IBM Granite model"""
    if st.session_state.model is None or st.session_state.tokenizer is None:
        return "Model not loaded. Please wait for the model to initialize."
    
    try:
        inputs = st.session_state.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(st.session_state.model.device)
        
        with torch.no_grad():
            outputs = st.session_state.model.generate(
                **inputs, 
                max_new_tokens=max_tokens,
                temperature=0.7,
                do_sample=True,
                pad_token_id=st.session_state.tokenizer.eos_token_id
            )
        
        response = st.session_state.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1]:], 
            skip_special_tokens=True
        )
        return response.strip()
    except Exception as e:
        return f"Error generating response: {str(e)}"

def extract_text_from_pdf(pdf_file):
    """Extract text from PDF using PyMuPDF"""
    try:
        pdf_document = PyMuPDF.open(stream=pdf_file.read(), filetype="pdf")
        text = ""
        for page_num in range(len(pdf_document)):
            page = pdf_document.load_page(page_num)
            text += page.get_text()
        pdf_document.close()
        return text
    except Exception as e:
        st.error(f"Error extracting text from PDF: {str(e)}")
        return ""

def chunk_text(text: str, chunk_size: int = 500) -> List[str]:
    """Split text into chunks for processing"""
    words = text.split()
    chunks = []
    current_chunk = []
    current_size = 0
    
    for word in words:
        current_chunk.append(word)
        current_size += len(word) + 1
        
        if current_size >= chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_size = 0
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

def create_simple_embeddings(texts: List[str]) -> np.ndarray:
    """Create simple word-based embeddings (since we're using only Granite model)"""
    # This is a simplified embedding approach using word frequency
    # In a real implementation, you might want to use the Granite model for embeddings
    all_words = set()
    for text in texts:
        all_words.update(text.lower().split())
    
    word_to_idx = {word: idx for idx, word in enumerate(all_words)}
    embeddings = []
    
    for text in texts:
        embedding = np.zeros(len(word_to_idx))
        words = text.lower().split()
        for word in words:
            if word in word_to_idx:
                embedding[word_to_idx[word]] += 1
        # Normalize
        if np.linalg.norm(embedding) > 0:
            embedding = embedding / np.linalg.norm(embedding)
        embeddings.append(embedding)
    
    return np.array(embeddings)

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎓 AI Study Mate</h1>
        <p>Your intelligent companion for enhanced learning with IBM Granite AI</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    if st.session_state.model is None:
        model, tokenizer = load_model()
        if model and tokenizer:
            st.session_state.model = model
            st.session_state.tokenizer = tokenizer
            st.success("✅ IBM Granite model loaded successfully!")
        else:
            st.error("❌ Failed to load model. Please check your internet connection and try again.")
            return
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🎯 Study Features")
        feature = st.selectbox(
            "Choose a feature:",
            [
                "💬 AI Chat Assistant",
                "📚 Document Q&A",
                "📝 Study Notes Generator",
                "🧠 Quiz Generator",
                "📖 Text Summarizer",
                "🎯 Study Planner"
            ]
        )
        
        st.markdown("---")
        st.markdown("### 📊 Session Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{len(st.session_state.chat_history)}</h3>
                <p>Messages</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{len(st.session_state.study_notes)}</h3>
                <p>Notes</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Feature implementations
    if feature == "💬 AI Chat Assistant":
        chat_assistant()
    elif feature == "📚 Document Q&A":
        document_qa()
    elif feature == "📝 Study Notes Generator":
        notes_generator()
    elif feature == "🧠 Quiz Generator":
        quiz_generator()
    elif feature == "📖 Text Summarizer":
        text_summarizer()
    elif feature == "🎯 Study Planner":
        study_planner()

def chat_assistant():
    st.markdown("""
    <div class="feature-card">
        <h2>💬 AI Chat Assistant</h2>
        <p>Have a conversation with your AI study mate. Ask questions, get explanations, or discuss any topic!</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for i, (role, message) in enumerate(st.session_state.chat_history):
            if role == "user":
                st.markdown(f"""
                <div class="chat-message user-message">
                    <strong>You:</strong> {message}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chat-message bot-message">
                    <strong>AI Study Mate:</strong> {message}
                </div>
                """, unsafe_allow_html=True)
    
    # Chat input
    user_input = st.chat_input("Ask me anything about your studies...")
    
    if user_input:
        # Add user message to history
        st.session_state.chat_history.append(("user", user_input))
        
        # Generate response
        messages = [{"role": "user", "content": f"As a helpful study assistant, please answer: {user_input}"}]
        response = generate_response(messages)
        
        # Add AI response to history
        st.session_state.chat_history.append(("assistant", response))
        st.rerun()

def document_qa():
    st.markdown("""
    <div class="feature-card">
        <h2>📚 Document Q&A</h2>
        <p>Upload a PDF document and ask questions about its content!</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload a PDF document", type="pdf")
    
    if uploaded_file:
        # Extract text from PDF
        with st.spinner("Processing document..."):
            text = extract_text_from_pdf(uploaded_file)
            
            if text:
                # Chunk the text
                chunks = chunk_text(text)
                st.session_state.document_chunks = chunks
                
                # Create embeddings
                embeddings = create_simple_embeddings(chunks)
                
                # Create FAISS index
                dimension = embeddings.shape[1]
                index = faiss.IndexFlatL2(dimension)
                index.add(embeddings.astype('float32'))
                st.session_state.document_embeddings = index
                
                st.success(f"✅ Document processed! Found {len(chunks)} text chunks.")
                
                # Q&A Interface
                question = st.text_input("Ask a question about the document:")
                
                if question and st.session_state.document_embeddings:
                    # Find relevant chunks
                    query_embedding = create_simple_embeddings([question])
                    _, indices = st.session_state.document_embeddings.search(
                        query_embedding.astype('float32'), k=3
                    )
                    
                    relevant_text = " ".join([
                        st.session_state.document_chunks[i] for i in indices[0]
                    ])
                    
                    # Generate answer
                    messages = [{
                        "role": "user", 
                        "content": f"Based on this context: {relevant_text}\n\nQuestion: {question}\n\nProvide a helpful answer based on the context."
                    }]
                    
                    answer = generate_response(messages, max_tokens=300)
                    
                    st.markdown("### Answer:")
                    st.markdown(f"""
                    <div class="chat-message bot-message">
                        {answer}
                    </div>
                    """, unsafe_allow_html=True)

def notes_generator():
    st.markdown("""
    <div class="feature-card">
        <h2>📝 Study Notes Generator</h2>
        <p>Generate comprehensive study notes on any topic!</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        topic = st.text_input("Enter a topic for study notes:")
        detail_level = st.selectbox("Detail Level:", ["Brief", "Detailed", "Comprehensive"])
    
    with col2:
        if st.button("Generate Notes", type="primary"):
            if topic:
                with st.spinner("Generating study notes..."):
                    prompt = f"Create {detail_level.lower()} study notes on the topic: {topic}. Include key concepts, important points, and examples where appropriate."
                    
                    messages = [{"role": "user", "content": prompt}]
                    notes = generate_response(messages, max_tokens=400)
                    
                    # Save notes
                    st.session_state.study_notes.append({
                        "topic": topic,
                        "notes": notes,
                        "level": detail_level
                    })
                    
                    st.success("Notes generated!")
    
    # Display generated notes
    if st.session_state.study_notes:
        st.markdown("### 📚 Your Study Notes")
        for i, note in enumerate(st.session_state.study_notes):
            with st.expander(f"{note['topic']} ({note['level']})"):
                st.markdown(note['notes'])
                if st.button(f"Delete", key=f"delete_note_{i}"):
                    st.session_state.study_notes.pop(i)
                    st.rerun()

def quiz_generator():
    st.markdown("""
    <div class="feature-card">
        <h2>🧠 Quiz Generator</h2>
        <p>Test your knowledge with AI-generated quizzes!</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        quiz_topic = st.text_input("Enter a topic for the quiz:")
        num_questions = st.slider("Number of questions:", 1, 10, 5)
        difficulty = st.selectbox("Difficulty:", ["Easy", "Medium", "Hard"])
    
    with col2:
        if st.button("Generate Quiz", type="primary"):
            if quiz_topic:
                with st.spinner("Generating quiz questions..."):
                    prompt = f"Create {num_questions} {difficulty.lower()} multiple-choice questions about {quiz_topic}. Format each question with the question followed by 4 options (A, B, C, D) and indicate the correct answer."
                    
                    messages = [{"role": "user", "content": prompt}]
                    quiz_content = generate_response(messages, max_tokens=500)
                    
                    st.session_state.quiz_questions = [{
                        "topic": quiz_topic,
                        "difficulty": difficulty,
                        "content": quiz_content
                    }]
                    
                    st.success("Quiz generated!")
    
    # Display quiz
    if st.session_state.quiz_questions:
        st.markdown("### 🎯 Your Quiz")
        for quiz in st.session_state.quiz_questions:
            st.markdown(f"**Topic:** {quiz['topic']} | **Difficulty:** {quiz['difficulty']}")
            st.markdown(quiz['content'])

def text_summarizer():
    st.markdown("""
    <div class="feature-card">
        <h2>📖 Text Summarizer</h2>
        <p>Get concise summaries of long texts or articles!</p>
    </div>
    """, unsafe_allow_html=True)
    
    text_input = st.text_area("Enter text to summarize:", height=200)
    
    col1, col2 = st.columns([1, 1])
    with col1:
        summary_length = st.selectbox("Summary Length:", ["Short", "Medium", "Long"])
    
    with col2:
        if st.button("Summarize", type="primary"):
            if text_input:
                with st.spinner("Creating summary..."):
                    prompt = f"Please provide a {summary_length.lower()} summary of the following text:\n\n{text_input}"
                    
                    messages = [{"role": "user", "content": prompt}]
                    summary = generate_response(messages, max_tokens=300)
                    
                    st.markdown("### Summary:")
                    st.markdown(f"""
                    <div class="chat-message bot-message">
                        {summary}
                    </div>
                    """, unsafe_allow_html=True)

def study_planner():
    st.markdown("""
    <div class="feature-card">
        <h2>🎯 Study Planner</h2>
        <p>Create personalized study plans and schedules!</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        subject = st.text_input("Subject/Topic:")
        study_duration = st.selectbox("Study Period:", ["1 week", "2 weeks", "1 month", "3 months"])
        daily_hours = st.slider("Hours per day:", 1, 8, 2)
    
    with col2:
        study_goal = st.text_area("Study Goal/Exam:", height=100)
        learning_style = st.selectbox("Preferred Learning Style:", 
                                    ["Visual", "Auditory", "Reading/Writing", "Kinesthetic", "Mixed"])
    
    if st.button("Create Study Plan", type="primary"):
        if subject and study_goal:
            with st.spinner("Creating personalized study plan..."):
                prompt = f"""Create a detailed study plan for:
                Subject: {subject}
                Duration: {study_duration}
                Daily study time: {daily_hours} hours
                Goal: {study_goal}
                Learning style: {learning_style}
                
                Include weekly breakdowns, specific topics to cover, and study techniques suitable for the learning style."""
                
                messages = [{"role": "user", "content": prompt}]
                plan = generate_response(messages, max_tokens=500)
                
                st.markdown("### 📋 Your Personalized Study Plan")
                st.markdown(f"""
                <div class="feature-card">
                    {plan}
                </div>
                """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()