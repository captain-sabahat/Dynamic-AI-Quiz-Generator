import streamlit as st
import re
import os
import sys
from typing import Any, Dict
from dotenv import load_dotenv

# Add the parent directory to the Python path to allow imports from the 'backend' folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import functions from the backend agent module
from backend.quiz_agent import QuizState, build_quiz_generation_graph
# UPDATED: Replaced get_mock_performance with the new dynamic function get_student_performance
from backend.quiz_core import get_student_performance, get_weak_subject, update_student_performance, parse_questions
from backend.rag_engine import initialize_rag_db

load_dotenv()

# Sample RAG Content (for demonstration)
RAG_SAMPLE_TEXT = """
Photosynthesis is the process used by plants, algae, and cyanobacteria to convert light energy into chemical energy, through a process that converts water and carbon dioxide into sugars that can be used as energy. Chlorophyll, a green pigment, is essential for photosynthesis and is found in the chloroplasts of plant cells. The overall balanced chemical equation for photosynthesis is $6CO_2 + 6H_2O + \\text{light energy} \\rightarrow C_6H_{12}O_6 + 6O_2$. Cellular respiration is the process by which organisms combine oxygen with food molecules, diverting the chemical energy in these substances into life-sustaining activities and discarding waste products, such as carbon dioxide and water. Both processes are vital for the Earth's ecosystem.
The human circulatory system, also called the cardiovascular system, consists of the heart, blood vessels, and blood. Its primary function is to transport nutrients, oxygen, carbon dioxide, hormones, and blood cells to and from the cells of the body to provide nourishment and help in fighting diseases, stabilize body temperature and pH. The heart is a muscular organ that pumps blood throughout the body. There are three types of blood vessels: arteries, veins, and capillaries. Arteries carry oxygenated blood away from the heart, veins carry deoxygenated blood back to the heart, and capillaries are tiny blood vessels that connect arteries and veins.
"""

# --- Initialize FAISS Vector Store using st.cache_resource ---
@st.cache_resource
def get_faiss_vector_store():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("❌ Google Gemini API Key not found. Please set GOOGLE_API_KEY in your .env file.")
        st.stop()
    
    try:
        vector_store = initialize_rag_db(RAG_SAMPLE_TEXT)
        st.success("✅ RAG knowledge base initialized successfully!")
        return vector_store
    except Exception as e:
        st.error(f"❌ Error initializing RAG knowledge base: {e}")
        st.stop()

# Initialize the vector store at app startup
vector_store = get_faiss_vector_store()

# --- Initialize Session State variables ---
if "quiz_started" not in st.session_state: st.session_state["quiz_started"] = False
if "questions" not in st.session_state: st.session_state["questions"] = []
if "temp_metadata" not in st.session_state: st.session_state["temp_metadata"] = None
if "student_answers" not in st.session_state: st.session_state["student_answers"] = []
if "current_q" not in st.session_state: st.session_state["current_q"] = 0
if "feedback_generated" not in st.session_state: st.session_state["feedback_generated"] = False
if "student_id" not in st.session_state: st.session_state["student_id"] = "S001" # Set a default student ID
if "performance_data" not in st.session_state:
    # UPDATED: Use the new get_student_performance function
    st.session_state["performance_data"] = get_student_performance(st.session_state["student_id"], "Class 3")
if "last_quiz_score" not in st.session_state: st.session_state["last_quiz_score"] = None
if "last_quiz_subject" not in st.session_state: st.session_state["last_quiz_subject"] = None

# Class to subjects mapping (includes Classes 3–12 with regional languages)
# This mapping is now in quiz_core.py as well, but kept here for UI logic.
class_subject_map = {
    # Primary Classes
    "Class 1": ["English", "Hindi", "Mathematics", "EVS"],
    "Class 2": ["English", "Hindi", "Mathematics", "EVS"],
    "Class 3": ["English", "Hindi", "Mathematics", "EVS"],
    "Class 4": ["English", "Hindi", "Mathematics", "EVS"],
    "Class 5": ["English", "Hindi", "Mathematics", "EVS"],
    
    # Middle Classes
    "Class 6": ["English", "Hindi", "Mathematics", "Science", "Social Science", "Sanskrit", "Computer Science"],
    "Class 7": ["English", "Hindi", "Mathematics", "Science", "Social Science", "Sanskrit", "Computer Science"],
    "Class 8": ["English", "Hindi", "Mathematics", "Science", "Social Science", "Sanskrit", "Computer Science"],
    
    # Secondary Classes (Board Exams)
    "Class 9": ["English", "Hindi", "Mathematics", "Science", "Social Science", "Sanskrit", "Computer Applications", "Information Technology"],
    "Class 10": ["English", "Hindi", "Mathematics", "Science", "Social Science", "Sanskrit", "Computer Applications", "Information Technology"],

    # Senior Secondary Classes (Streams)
    "Class 11 (Science)": ["Physics", "Chemistry", "Biology", "Mathematics", "English", "Computer Science", "Physical Education", "Informatics Practices"],
    "Class 12 (Science)": ["Physics", "Chemistry", "Biology", "Mathematics", "English", "Computer Science", "Physical Education", "Informatics Practices"],
    
    "Class 11 (Commerce)": ["Accountancy", "Business Studies", "Economics", "Mathematics", "English", "Informatics Practices", "Physical Education"],
    "Class 12 (Commerce)": ["Accountancy", "Business Studies", "Economics", "Mathematics", "English", "Informatics Practices", "Physical Education"],

    "Class 11 (Arts)": ["History", "Geography", "Political Science", "Economics", "Sociology", "Psychology", "English", "Hindi", "Physical Education"],
    "Class 12 (Arts)": ["History", "Geography", "Political Science", "Economics", "Sociology", "Psychology", "English", "Hindi", "Physical Education"]
}

# --- UI CONFIGURATION ---
st.set_page_config(page_title="AI Quiz Generator", layout="centered")

# --- SIDEBAR FOR PERFORMANCE OVERVIEW ---
st.sidebar.header("Student Performance Overview")

# Dynamically fetch performance data from session state
performance = st.session_state["performance_data"]
weak_subject = get_weak_subject(performance)
student_id = performance.get("student_id", "Not available")

st.sidebar.markdown(f"**Student ID:** `{student_id}`")
st.sidebar.markdown(f"**Class:** `{performance.get('class', 'N/A')}`")

st.sidebar.subheader("Past Scores")
for subject, score in performance["subject_scores"].items():
    st.sidebar.write(f"- **{subject}:** {score}%")
st.sidebar.markdown(f"**Learning Gap:** :red[**{weak_subject}**]")

if st.session_state["last_quiz_subject"] and st.session_state["last_quiz_score"] is not None:
    st.sidebar.info(f"**Last Quiz:** **{st.session_state['last_quiz_subject']}** - **{st.session_state['last_quiz_score']}%**")

st.sidebar.caption("Performance data is dynamic and updates with each quiz.")


# --- MAIN CONTENT ---
st.title("📚 AI-Powered Quiz for Rural Learners")

# Input form for quiz generation
with st.form(key="quiz_form"):
    st.markdown("### Enter Quiz Details")
    
    # Allow the user to input a student ID, which will be used to load/create their profile
    st.session_state["student_id"] = st.text_input("Enter Student ID", value=st.session_state["student_id"])
    
    language = st.selectbox("🌐 Select Language", options=["English", "Hindi"], index=0)
    class_selected = st.selectbox("🎓 Select Class", options=["-- Select Class --"] + list(class_subject_map.keys()))
    auto_detect = st.checkbox("📊 Auto-detect subject based on my past performance", help="This uses past performance data to find a weak subject.")
    
    selected_subject = None
    if not auto_detect and class_selected != "-- Select Class --":
        subjects_for_class = class_subject_map.get(class_selected, [])
        selected_subject = st.selectbox("📘 Select Subject", options=["-- Select Subject --"] + subjects_for_class)
    
    num_questions = st.slider("❓ How many questions do you want?", min_value=5, max_value=30, step=1, value=5)
    
    submit_button = st.form_submit_button("Start Quiz 🚀")

    if submit_button:
        final_subject_for_agent = None
        final_class_for_agent = class_selected

        if class_selected == "-- Select Class --":
            st.warning("⚠️ Please select a valid class to continue.")
            st.stop()
        
        # Load or initialize performance data for the selected student and class
        # UPDATED: Use the new function with the student ID from the input
        st.session_state["performance_data"] = get_student_performance(st.session_state["student_id"], final_class_for_agent)

        if auto_detect:
            auto_detected_subject = get_weak_subject(st.session_state["performance_data"])
            st.info(f"💡 Auto-detected weak subject: **{auto_detected_subject}** (based on current performance).")
            final_subject_for_agent = auto_detected_subject
        else:
            if selected_subject is None or selected_subject == "-- Select Subject --":
                st.warning("⚠️ Please choose a subject or enable auto-detect.")
                st.stop()
            else:
                final_subject_for_agent = selected_subject

        # Reset session state for a new quiz
        st.session_state['quiz_started'] = False
        st.session_state['questions'] = []
        st.session_state['temp_metadata'] = None
        st.session_state['student_answers'] = []
        st.session_state['current_q'] = 0
        st.session_state['feedback_generated'] = False
        st.session_state['feedback_text'] = None

        st.session_state['language'] = language
        st.session_state['num_questions'] = num_questions
        st.session_state['class'] = final_class_for_agent
        st.session_state['subject'] = final_subject_for_agent
        st.session_state['auto_detect'] = auto_detect
        st.session_state['quiz_started'] = True
        st.rerun()

# --- QUIZ GENERATION AND DISPLAY PHASE ---
if st.session_state.get('quiz_started') and not st.session_state.get("feedback_generated"):
    if not st.session_state.get("questions"):
        with st.spinner("🎯 Generating questions..."):
            initial_state: QuizState = {
                "n": st.session_state['num_questions'],
                "class_name": st.session_state['class'],
                "subject": st.session_state['subject'],
                "language": st.session_state['language'],
                "include_rag": st.session_state['auto_detect'],
                "vector_store": vector_store,
                "retries": 0,
                "questions_metadata": None,
                "student_answers": None,
                "feedback_text": None,
                "student_performance": st.session_state["performance_data"]
            }
            
            app = build_quiz_generation_graph()
            final_state = app.invoke(initial_state, config={"configurable": {"start_node": "generate"}})
            
            if final_state.get("questions_metadata"):
                st.session_state["questions"] = final_state["questions_metadata"]
                st.session_state["temp_metadata"] = final_state["questions_metadata"]
                st.session_state["current_q"] = 0
                st.session_state["student_answers"] = []
                st.success("✅ Questions Ready!")
                st.rerun()
            else:
                st.error("❌ Failed to generate questions. Please try again.")
                st.session_state['quiz_started'] = False
    
    # Display one question at a time
    if st.session_state.get("questions") and st.session_state["current_q"] < len(st.session_state["questions"]):
        qn = st.session_state["questions"][st.session_state["current_q"]]
        st.markdown(
            f"""
            <div style='font-size:28px; font-weight:800; color:#645; margin-bottom:15px;'>
                Question {st.session_state['current_q'] + 1}: {qn['question']}
            </div>
            """, 
            unsafe_allow_html=True
        )

        options = qn["options"]
        for key, value in options.items():
            if st.button(f"{key}. {value}", key=f"{key}_{st.session_state['current_q']}"):
                st.session_state["student_answers"].append(key)
                st.session_state["current_q"] += 1
                st.rerun()

    # When all questions are answered, trigger the evaluation phase
    elif st.session_state.get("questions") and st.session_state["current_q"] == len(st.session_state["questions"]):
        with st.spinner("🧠 Analyzing your answers and generating feedback..."):
            evaluation_state: QuizState = {
                "n": st.session_state['num_questions'],
                "class_name": st.session_state['class'],
                "subject": st.session_state['subject'],
                "language": st.session_state['language'],
                "include_rag": st.session_state['auto_detect'],
                "vector_store": vector_store,
                "retries": 0,
                "questions_metadata": st.session_state["temp_metadata"],
                "student_answers": st.session_state["student_answers"],
                "feedback_text": None,
                "student_performance": st.session_state["performance_data"]
            }

            app = build_quiz_generation_graph()
            final_state = app.invoke(evaluation_state, config={"configurable": {"start_node": "evaluate_feedback"}})

            if final_state.get("feedback_text"):
                st.session_state["feedback_text"] = final_state["feedback_text"]
                st.session_state["feedback_generated"] = True
                
                # --- UPDATE SESSION STATE WITH NEW PERFORMANCE DATA ---
                st.session_state["performance_data"] = final_state["student_performance"]
                st.session_state["last_quiz_subject"] = st.session_state['subject']
                
                correct_count = 0
                if st.session_state.get("temp_metadata") and st.session_state.get("student_answers"):
                    for i, q in enumerate(st.session_state["temp_metadata"]):
                        if i < len(st.session_state["student_answers"]) and q["correct"] == st.session_state["student_answers"][i]:
                            correct_count += 1
                    total_questions = len(st.session_state['temp_metadata'])
                    score_percent = round((correct_count / total_questions) * 100)
                    st.session_state["last_quiz_score"] = score_percent
                    
                st.rerun()
            else:
                st.error("❌ Failed to generate feedback.")
                st.session_state["feedback_generated"] = True
                st.session_state["feedback_text"] = "An error occurred while generating feedback."
                st.rerun()

# --- DISPLAY FEEDBACK AND RESULTS PHASE ---
if st.session_state.get("feedback_generated"):
    st.markdown("## 📊 Quiz Results and Personalized Feedback")
    st.markdown(st.session_state["feedback_text"])
    
    st.markdown("---")
    st.markdown("### Quiz Summary")
    
    correct_count = 0
    if st.session_state.get("temp_metadata") and st.session_state.get("student_answers"):
        for i, q in enumerate(st.session_state["temp_metadata"]):
            if i < len(st.session_state["student_answers"]) and q["correct"] == st.session_state["student_answers"][i]:
                correct_count += 1
        st.write(f"Your Score: {correct_count} / {len(st.session_state['temp_metadata'])}")
    
    if st.button("Start New Quiz"):
        # Reset state for a new quiz, but preserve performance data and student ID
        st.session_state["quiz_started"] = False
        st.session_state["questions"] = []
        st.session_state["temp_metadata"] = None
        st.session_state["student_answers"] = []
        st.session_state["current_q"] = 0
        st.session_state["feedback_generated"] = False
        st.session_state["feedback_text"] = None
        st.session_state["last_quiz_score"] = None
        st.session_state["last_quiz_subject"] = None
        st.rerun()
