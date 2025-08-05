from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os
import uvicorn
from datetime import datetime
import logging
import json

# Railway-optimized environment setup
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# Configure logging for Railway
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI/ML Product Form Intelligence Service",
    description="Dynamic question generation and transparency scoring using NLP/LLM",
    version="1.0.0"
)


# Models for request/response
class ProductInfo(BaseModel):
    product_name: str
    category: str
    description: Optional[str] = ""
    current_answers: Optional[Dict[str, Any]] = {}


class QuestionRequest(BaseModel):
    product_info: ProductInfo
    num_questions: Optional[int] = 3
    question_type: Optional[str] = "general"


class GeneratedQuestion(BaseModel):
    id: str
    question: str
    question_type: str
    priority: int
    suggested_answer_format: str


class QuestionsResponse(BaseModel):
    questions: List[GeneratedQuestion]
    context: str
    timestamp: str


class TransparencyRequest(BaseModel):
    product_info: ProductInfo
    answers: Dict[str, Any]


class TransparencyResponse(BaseModel):
    score: float
    breakdown: Dict[str, float]
    recommendations: List[str]
    timestamp: str


class AIQuestionGenerator:
    def __init__(self):
        # Railway-optimized initialization with fallback-first approach
        self.question_generator = None

        # Predefined question templates by category
        self.question_templates = {
            "general": [
                "What are the main features of {product_name}?",
                "Who is the target audience for {product_name}?",
                "What problem does {product_name} solve?",
                "How does {product_name} compare to competitors?",
                "What is the pricing strategy for {product_name}?",
                "What makes {product_name} unique in the {category} market?",
                "How user-friendly is {product_name}?",
                "What are the key benefits of using {product_name}?"
            ],
            "technical": [
                "What technologies are used in {product_name}?",
                "What are the system requirements for {product_name}?",
                "How scalable is {product_name}?",
                "What security measures are implemented in {product_name}?",
                "What APIs or integrations does {product_name} support?",
                "What is the technical architecture of {product_name}?",
                "How does {product_name} handle data processing?",
                "What are the performance benchmarks for {product_name}?"
            ],
            "market": [
                "What is the market size for {product_name}?",
                "What are the key market trends affecting {product_name}?",
                "Who are the main competitors of {product_name}?",
                "What is the go-to-market strategy for {product_name}?",
                "What are the revenue projections for {product_name}?",
                "What is the total addressable market for {product_name}?",
                "How does {product_name} differentiate from existing solutions?",
                "What are the market entry barriers for {product_name}?"
            ],
            "compliance": [
                "What regulatory requirements does {product_name} need to meet?",
                "How does {product_name} handle data privacy?",
                "What certifications does {product_name} have?",
                "How does {product_name} ensure accessibility compliance?",
                "What are the legal considerations for {product_name}?",
                "Does {product_name} comply with GDPR regulations?",
                "What industry standards does {product_name} follow?",
                "How does {product_name} handle user consent and data rights?"
            ]
        }

        # Try to load AI model in background (Railway might have limited resources)
        try:
            self._initialize_ai_model()
        except Exception as e:
            logger.info("Using template-based question generation for optimal Railway performance")

    def _initialize_ai_model(self):
        """Try to initialize AI model - graceful fallback if fails"""
        try:
            from transformers import pipeline
            import torch

            # Use CPU-only, lightweight model for Railway
            self.question_generator = pipeline(
                "text2text-generation",
                model="google/flan-t5-small",
                device=-1,  # CPU only
                torch_dtype=torch.float32
            )
            logger.info("✅ AI model loaded successfully")
        except Exception as e:
            logger.info("Using template-based generation (Railway optimized)")
            self.question_generator = None

    def generate_questions_with_ai(self, product_info: ProductInfo, num_questions: int, question_type: str) -> List[
        GeneratedQuestion]:
        """Generate questions using AI model if available"""
        if not self.question_generator:
            return self.generate_questions_fallback(product_info, num_questions, question_type)

        questions = []
        try:
            for i in range(num_questions):
                prompt = f"Generate a {question_type} question about {product_info.product_name} in {product_info.category}:"

                result = self.question_generator(
                    prompt,
                    max_length=80,
                    num_return_sequences=1,
                    temperature=0.7,
                    do_sample=True
                )

                question_text = result[0]['generated_text'].strip()
                if not question_text or len(question_text) < 10:
                    # Fallback to template if AI generates poor output
                    return self.generate_questions_fallback(product_info, num_questions, question_type)

                questions.append(GeneratedQuestion(
                    id=f"ai_q_{i + 1}_{question_type}",
                    question=question_text,
                    question_type=question_type,
                    priority=i + 1,
                    suggested_answer_format="text"
                ))
        except Exception:
            return self.generate_questions_fallback(product_info, num_questions, question_type)

        return questions

    def generate_questions_fallback(self, product_info: ProductInfo, num_questions: int, question_type: str) -> List[
        GeneratedQuestion]:
        """Template-based question generation - reliable and fast"""
        templates = self.question_templates.get(question_type, self.question_templates["general"])
        questions = []

        # Ensure we don't exceed available templates
        available_templates = len(templates)
        num_to_generate = min(num_questions, available_templates)

        for i in range(num_to_generate):
            question_text = templates[i].format(
                product_name=product_info.product_name,
                category=product_info.category
            )

            questions.append(GeneratedQuestion(
                id=f"template_q_{i + 1}_{question_type}",
                question=question_text,
                question_type=question_type,
                priority=i + 1,
                suggested_answer_format="text"
            ))

        return questions

    def calculate_transparency_score(self, product_info: ProductInfo, answers: Dict[str, Any]) -> TransparencyResponse:
        """Calculate transparency score based on answers"""
        total_questions = len(answers)
        if total_questions == 0:
            return TransparencyResponse(
                score=0.0,
                breakdown={"completeness": 0.0, "detail": 0.0, "clarity": 0.0},
                recommendations=["Please provide answers to calculate transparency score"],
                timestamp=datetime.now().isoformat()
            )

        # Scoring algorithm
        completeness_score = min(total_questions / 8.0, 1.0)  # Normalize to 8 questions

        detail_scores = []
        clarity_scores = []

        for answer in answers.values():
            if isinstance(answer, str):
                # Detail score based on length and content
                word_count = len(answer.split())
                detail_score = min(word_count / 30.0, 1.0)  # Normalize to 30 words
                detail_scores.append(detail_score)

                # Clarity score based on length and structure
                char_count = len(answer.strip())
                has_specifics = any(char.isdigit() or char in ['%', '$', '€', '£'] for char in answer)

                clarity_score = 0.3  # Base score
                if char_count > 50: clarity_score += 0.2
                if char_count > 100: clarity_score += 0.2
                if has_specifics: clarity_score += 0.2
                if '.' in answer and len(answer.split('.')) > 1: clarity_score += 0.1

                clarity_scores.append(min(clarity_score, 1.0))
            else:
                detail_scores.append(0.5)
                clarity_scores.append(0.5)

        avg_detail = sum(detail_scores) / len(detail_scores) if detail_scores else 0
        avg_clarity = sum(clarity_scores) / len(clarity_scores) if clarity_scores else 0

        # Weighted overall score
        overall_score = (completeness_score * 0.4 + avg_detail * 0.3 + avg_clarity * 0.3)

        # Generate actionable recommendations
        recommendations = []
        if completeness_score < 0.5:
            recommendations.append("Answer more questions to improve completeness score")
        elif completeness_score < 0.8:
            recommendations.append("Consider answering additional questions for better transparency")

        if avg_detail < 0.4:
            recommendations.append("Provide more detailed and comprehensive answers")
        elif avg_detail < 0.7:
            recommendations.append("Add more specific details and examples to your answers")

        if avg_clarity < 0.5:
            recommendations.append("Make answers clearer with specific metrics and examples")
        elif avg_clarity < 0.8:
            recommendations.append("Include more concrete data points (numbers, percentages, etc.)")

        if overall_score > 0.8:
            recommendations.append("Excellent transparency! Consider highlighting key achievements.")

        return TransparencyResponse(
            score=round(overall_score, 3),
            breakdown={
                "completeness": round(completeness_score, 3),
                "detail": round(avg_detail, 3),
                "clarity": round(avg_clarity, 3)
            },
            recommendations=recommendations,
            timestamp=datetime.now().isoformat()
        )


# Initialize the AI generator
ai_generator = AIQuestionGenerator()


@app.get("/")
async def root():
    return {
        "message": "AI/ML Product Form Intelligence Service - Railway Deployment",
        "version": "1.0.0",
        "status": "✅ Service Running",
        "endpoints": {
            "generate_questions": "/generate-questions",
            "transparency_score": "/transparency-score",
            "health": "/health",
            "docs": "/docs"
        },
        "features": [
            "Dynamic Question Generation (4 types: general, technical, market, compliance)",
            "Transparency Scoring with detailed breakdown",
            "Template-based fallback for reliability",
            "AI-enhanced question generation when available"
        ]
    }


@app.get("/health")
async def health_check():
    model_status = "AI Model Loaded" if ai_generator.question_generator else "Template Mode (Reliable)"
    return {
        "status": "healthy",
        "model_status": model_status,
        "timestamp": datetime.now().isoformat(),
        "railway_optimized": True
    }


@app.post("/generate-questions", response_model=QuestionsResponse)
async def generate_questions(request: QuestionRequest):
    """Generate dynamic follow-up questions based on product information"""
    try:
        logger.info(
            f"Generating {request.num_questions} {request.question_type} questions for: {request.product_info.product_name}")

        # Use AI if available, otherwise use reliable templates
        questions = ai_generator.generate_questions_with_ai(
            request.product_info,
            request.num_questions,
            request.question_type
        )

        context = f"Generated {len(questions)} {request.question_type} questions for {request.product_info.product_name} in {request.product_info.category} category"

        return QuestionsResponse(
            questions=questions,
            context=context,
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        logger.error(f"Error generating questions: {e}")
        raise HTTPException(status_code=500, detail=f"Error generating questions: {str(e)}")


@app.post("/transparency-score", response_model=TransparencyResponse)
async def calculate_transparency_score(request: TransparencyRequest):
    """Calculate transparency/validation score for the product"""
    try:
        logger.info(f"Calculating transparency score for: {request.product_info.product_name}")

        score_response = ai_generator.calculate_transparency_score(
            request.product_info,
            request.answers
        )

        return score_response

    except Exception as e:
        logger.error(f"Error calculating transparency score: {e}")
        raise HTTPException(status_code=500, detail=f"Error calculating score: {str(e)}")


# Railway-specific startup
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port,
        log_level="info"
    )