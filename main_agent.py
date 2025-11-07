from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv
import joblib, os

load_dotenv()

# Load model + encoders
model = joblib.load("career_predictor_real.pkl")
le_career = joblib.load("label_encoder_career.pkl")
encoders = joblib.load("feature_encoders.pkl")
    
llm=ChatGroq(model="llama-3.3-70b-versatile",api_key=os.getenv("GROQ_API_KEY"))
memory=ConversationBufferMemory(return_messages=True)  

# --- Prompt Template ---
prompt_template = ChatPromptTemplate.from_template("""
You are an AI Career Counselor. 
The ML model has predicted a possible career path based on user attributes. 
Use your reasoning to explain why this is a good fit, what kind of roles they can pursue, and recommend 2 learning resources.

User Info:
Education: {education}
Interest: {interest}
Skill: {skill}
Personality: {personality}

Model Prediction: {prediction}

Respond in a friendly and structured way.
""")

print("🌟 Welcome to Smart Career Counseling AI Agent!\n")

education = input("Enter your education background (e.g., B.Tech, MBA, B.Sc): ")
interest = input("Enter your main interest (e.g., coding, design, research): ")
skill = input("Enter your top skill (e.g., Python, communication, problem-solving): ")
personality = input("Enter your personality type (e.g., introvert, extrovert, analytical): ")


# --- Encode inputs ---
encoded_features = []
for col, val in zip(["education", "interest", "skill", "personality"], [education, interest, skill, personality]):
    if val in encoders[col].classes_:
        encoded_features.append(encoders[col].transform([val])[0])
    else:
        # Handle unseen value
        encoded_features.append(0)

# --- ML Prediction ---
pred_encoded = model.predict([encoded_features])[0]
predicted_career = le_career.inverse_transform([pred_encoded])[0]


# --- Combine with LLM reasoning ---
response = llm.invoke(prompt_template.format(
    education=education,
    interest=interest,
    skill=skill,
    personality=personality,
    prediction=predicted_career
))

print("\n🎯 Career Recommendation:")
print(response.content)

