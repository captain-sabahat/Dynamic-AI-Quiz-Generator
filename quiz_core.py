# backend/quiz_core.py

# backend/quiz_core.py

import os
import re
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from backend.config import LLM_MODEL

load_dotenv()

# We need a central place to store and retrieve performance data. 
# In a real application, this would be a database. For this example, 
# we'll use a simple in-memory dictionary.
# NOTE: This will reset when the application restarts.
_STUDENT_PERFORMANCE_DB = {}

# Class to subjects mapping (needed here to initialize scores for a new student)
_CLASS_SUBJECT_MAP = {
    "General (Choose topic of your choice)": [],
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

def get_student_performance(student_id: str, class_name: str) -> Dict[str, Any]:
    """
    Dynamically gets or initializes student performance data.
    If the student ID is new, it creates a new record with all scores at 0.
    """
    if student_id not in _STUDENT_PERFORMANCE_DB:
        # Initialize a new student
        subjects = _CLASS_SUBJECT_MAP.get(class_name, [])
        subject_scores = {subject: 0 for subject in subjects}
        _STUDENT_PERFORMANCE_DB[student_id] = {
            "student_id": student_id,
            "class": class_name,
            "subject_scores": subject_scores
        }
        print(f"Initialized new student performance data for {student_id} in {class_name}.")
    
    return _STUDENT_PERFORMANCE_DB[student_id]


def get_weak_subject(performance: Dict[str, Any]):
    """
    Identifies the subject with the lowest score from the student's performance.
    """
    if not performance["subject_scores"]:
        return "N/A"
    return min(performance["subject_scores"], key=performance["subject_scores"].get)

def update_student_performance(performance_data: Dict[str, Any], subject: str, new_score: int) -> Dict[str, Any]:
    """
    Updates the student's performance data with a new score for a given subject.
    """
    if subject in performance_data["subject_scores"]:
        performance_data["subject_scores"][subject] = new_score
    else:
        # Add the new subject and score if it doesn't exist
        performance_data["subject_scores"][subject] = new_score
        
    return performance_data

# --- LANGCHAIN INTEGRATION FOR QUESTION GENERATION ---
def create_question_generator_chain(rag_context: Optional[str] = None):
    """
    Creates a LangChain chain for generating quiz questions using a Gemini model.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Google Gemini API Key not found.")

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.7, google_api_key=api_key)

    base_template = """
You are an AI quiz generator. Generate {n} multiple-choice questions for a student of {class_name}.
Topic(s): {subject_str}
"""
    if rag_context:
        base_template += f"\nUse the following provided context to generate questions:\nContext: {rag_context}\n"

    base_template += """
Each question must have exactly four options (A, B, C, D) and one correct answer.
The quiz must be in this language: {language}

Use the following format:
1. Question: ...
   A. ...
   B. ...
   C. ...
   D. ...
   Answer: A
"""
    prompt_template = PromptTemplate(
        input_variables=["n", "class_name", "subject_str", "language"],
        template=base_template
    )

    chain = prompt_template | llm | StrOutputParser()
    return chain

def generate_questions_with_langchain(n, class_name, subject, language, rag_context: Optional[str] = None):
    """
    Generates quiz questions using the LangChain-integrated Gemini model.
    """
    subject_str = ", ".join(subject) if isinstance(subject, list) else subject
    
    chain = create_question_generator_chain(rag_context=rag_context)
    response_text = chain.invoke({
        "n": n,
        "class_name": class_name,
        "subject_str": subject_str,
        "language": language
    })
    return response_text

def create_feedback_chain():
    """
    Creates a LangChain chain for generating personalized feedback.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Google Gemini API Key not found.")

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.7, google_api_key=api_key)

    feedback_template = """
Based on a student's performance on a quiz and their incorrect answers, provide a short, encouraging, and personalized feedback summary.
Identify the student's areas of strength and weakness based on the correct/incorrect answers.
The goal is to help the student understand where they need to improve.
The output should be a few paragraphs of text.

Student Score: {score}%
Total Questions: {total_questions}
Correct Answers: {correct_answers}
Incorrect Answers with Details:
{incorrect_answers_details}
---
Generated Feedback:
"""
    prompt_template = PromptTemplate(
        input_variables=["score", "total_questions", "correct_answers", "incorrect_answers_details"],
        template=feedback_template
    )
    chain = prompt_template | llm | StrOutputParser()
    return chain


# --- PARSE AND EVALUATE ---
def parse_questions(raw_text):
    """
    Parses the raw text output from the LLM into a structured list of questions.
    """
    questions = []
    pattern = r"\d+\.\s*Question:(.*?)\s*A\.(.*?)\s*B\.(.*?)\s*C\.(.*?)\s*D\.(.*?)\s*Answer:\s*([ABCD])"
    matches = re.findall(pattern, raw_text, re.DOTALL)
    for match in matches:
        q = {
            "question": match[0].strip(),
            "options": {
                "A": match[1].strip(),
                "B": match[2].strip(),
                "C": match[3].strip(),
                "D": match[4].strip(),
            },
            "correct": match[5].strip()
        }
        questions.append(q)
    return questions