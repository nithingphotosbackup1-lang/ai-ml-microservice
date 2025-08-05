# test_deployment.py
import requests

# Replace with your actual Railway URL
BASE_URL = "https://your-railway-url.railway.app"

# Test the service
response = requests.get(BASE_URL)
print("✅ Service Status:", response.json()['status'])

# Test question generation
response = requests.post(f"{BASE_URL}/generate-questions", json={
    "product_info": {
        "product_name": "Smart Watch",
        "category": "Wearables",
        "description": "Fitness tracking smartwatch"
    },
    "num_questions": 3,
    "question_type": "general"
})
print("✅ Questions Generated:", len(response.json()['questions']))