# backend/quiz_agent.py

# backend/quiz_agent.py

from typing import TypedDict, List, Optional, Any, Dict
from langgraph.graph import StateGraph, END

from backend.quiz_core import (
    generate_questions_with_langchain,
    create_feedback_chain,
    parse_questions,
    get_weak_subject,
    update_student_performance
)

from backend.rag_engine import get_rag_context, update_rag_db
from backend.config import MAX_RETRIES

# Define the state of our LangGraph.
class QuizState(TypedDict):
    n: int                         # Number of questions requested
    class_name: str                # Class name for the quiz
    subject: str | List[str]       # Subject(s) for the quiz
    language: str                  # Language for the quiz
    include_rag: bool              # Flag to indicate if RAG should be used
    vector_store: Any | None       # FAISS vector store object
    retries: int                   # Counter for regeneration attempts
    
    # New state variables for the two-phase flow
    questions_metadata: List[Dict] | None  # Temporary metadata for evaluation
    student_answers: List[str] | None      # Student's answers from the UI
    feedback_text: Optional[str]           # Generated feedback text from LLM
    student_performance: Dict[str, Any]    # Student's performance data, now part of the state

# --- NODE DEFINITIONS ---

def generate_quiz_node(state: QuizState) -> QuizState:
    """
    LangGraph node to generate quiz questions and temporary metadata.
    """
    print("--- LangGraph Node: Generating Quiz Questions ---")
    
    current_rag_context = None
    if state["include_rag"] and state.get("vector_store"):
        query_for_rag = ", ".join(state["subject"]) if isinstance(state["subject"], list) else state["subject"]
        current_rag_context = get_rag_context(query=query_for_rag, vector_store=state["vector_store"], k=2)

    raw_text = generate_questions_with_langchain(
        n=state["n"],
        class_name=state["class_name"],
        subject=state["subject"],
        language=state["language"],
        rag_context=current_rag_context
    )
    
    # Parse questions and store as temporary metadata for evaluation
    parsed = parse_questions(raw_text)
    
    # Return a new state dictionary with updates
    return {
        **state, 
        "questions_metadata": parsed, 
        "retries": state["retries"] + 1,
    }

def evaluate_and_feedback_node(state: QuizState) -> QuizState:
    """
    LangGraph node to evaluate student performance and generate feedback.
    This node now also updates the student's performance data.
    """
    print("--- LangGraph Node: Evaluating Quiz and Generating Feedback ---")
    
    questions = state["questions_metadata"]
    answers = state["student_answers"]
    
    if not questions or not answers:
        print("--- No questions or answers to evaluate. Skipping feedback. ---")
        return {**state, "feedback_text": "Could not generate feedback due to missing data."}
    
    correct_count = 0
    incorrect_answers_details = []
    
    for i, q in enumerate(questions):
        if i < len(answers) and q["correct"] == answers[i]:
            correct_count += 1
        else:
            incorrect_answers_details.append(
                f"Q{i+1}: {q['question']}\n  - Your answer: {q['options'].get(answers[i], 'Not Answered')}\n  - Correct answer: {q['options'][q['correct']]}\n"
            )

    score_percent = (correct_count / len(questions)) * 100
    
    incorrect_details_str = "\n".join(incorrect_answers_details)
    
    feedback_chain = create_feedback_chain()
    feedback_text = feedback_chain.invoke({
        "score": round(score_percent),
        "total_questions": len(questions),
        "correct_answers": correct_count,
        "incorrect_answers_details": incorrect_details_str
    })
    
    # Dynamically update the student's performance data in the state
    updated_performance = update_student_performance(
        performance_data=state["student_performance"],
        subject=state["subject"],
        new_score=round(score_percent)
    )

    # Clear temporary metadata after use
    state["questions_metadata"] = None
    
    return {
        **state, 
        "feedback_text": feedback_text,
        "student_performance": updated_performance
    }


def rag_update_node(state: QuizState) -> QuizState:
    """
    LangGraph node to update the RAG vector store with the generated feedback.
    """
    print("--- LangGraph Node: Updating RAG with new Feedback ---")
    if state.get("feedback_text") and state.get("vector_store"):
        updated_vector_store = update_rag_db(state["vector_store"], state["feedback_text"])
        # The vector store object is mutable, so we don't strictly need to return it,
        # but we do for clarity.
        return {**state, "vector_store": updated_vector_store}
    
    print("--- RAG Update: No feedback to update or vector store not found. ---")
    return state


# --- CONDITIONAL EDGE LOGIC ---

def decide_on_next_step(state: QuizState) -> str:
    """
    Conditional logic to decide whether to regenerate the quiz or end.
    For this version, we will simply end after one full cycle.
    """
    print("--- LangGraph Decision: Quiz cycle complete. Ending. ---")
    return "end"

# --- BUILD THE LANGGRAPH ---

def build_quiz_generation_graph():
    """
    Builds and compiles the LangGraph workflow for quiz generation, evaluation, and feedback.
    """
    workflow = StateGraph(QuizState)

    # Add all nodes
    workflow.add_node("generate", generate_quiz_node)
    workflow.add_node("evaluate_feedback", evaluate_and_feedback_node)
    workflow.add_node("rag_update", rag_update_node)

    # Set the entry point
    workflow.set_entry_point("generate")

    # Define edges
    workflow.add_edge("generate", "evaluate_feedback")
    workflow.add_edge("evaluate_feedback", "rag_update")
    
    # Define the conditional edge for the loop
    workflow.add_conditional_edges(
        "rag_update",
        decide_on_next_step,
        {
            "end": END
        }
    )

    app = workflow.compile()
    return app

# --- FUNCTION TO RUN THE QUIZ GENERATION AGENT ---

def run_quiz_agent(initial_state: QuizState) -> QuizState:
    """
    Runs the LangGraph agent to generate, evaluate, and parse quiz questions.
    Returns the final state after execution.
    """
    app = build_quiz_generation_graph()
    final_state = app.invoke(initial_state)
    return final_state