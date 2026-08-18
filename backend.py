from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import numpy as np
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------
# Optional semantic AI model
# ---------------------------------------------------------

try:
    from sentence_transformers import SentenceTransformer

    semantic_model = SentenceTransformer("all-MiniLM-L6-v2")
    SEMANTIC_AI = True
    print("Semantic AI model loaded successfully.")

except Exception as e:
    semantic_model = None
    SEMANTIC_AI = False
    print("Semantic model unavailable.")
    print("Using safe fallback recommendation engine.")


# ---------------------------------------------------------
# Flask application
# ---------------------------------------------------------

app = Flask(
    __name__,
    static_folder="frontend",
    static_url_path=""
)

CORS(app)


# ---------------------------------------------------------
# Sample student Reel interactions
# ---------------------------------------------------------

REELS = [
    {
        "id": "R01",
        "title": "Java Developer Monday Meme",
        "description": (
            "A funny programming meme about a Java developer "
            "debugging code and fixing application bugs."
        ),
        "category": "Programming",
        "watch": 0.96,
        "liked": True,
        "saved": False,
        "shared": False
    },

    {
        "id": "R02",
        "title": "A Day in the Life of a Software Engineer",
        "description": (
            "A software engineer works on applications, "
            "solves technical problems and collaborates with developers."
        ),
        "category": "Career",
        "watch": 0.91,
        "liked": True,
        "saved": True,
        "shared": False
    },

    {
        "id": "R03",
        "title": "Coding Interview Joke",
        "description": (
            "A programmer struggles with data structures, "
            "algorithms and coding interview questions."
        ),
        "category": "DSA",
        "watch": 0.89,
        "liked": True,
        "saved": True,
        "shared": False
    },

    {
        "id": "R04",
        "title": "Laptop Comparison for Programmers",
        "description": (
            "Comparison of laptop processors, RAM, battery life "
            "and performance for software development."
        ),
        "category": "Hardware",
        "watch": 0.87,
        "liked": True,
        "saved": False,
        "shared": False
    },

    {
        "id": "R05",
        "title": "Weekend Gaming Highlights",
        "description": (
            "Funny gaming moments, gameplay highlights and "
            "entertainment from a popular video game."
        ),
        "category": "Gaming",
        "watch": 0.55,
        "liked": False,
        "saved": False,
        "shared": False
    },

    {
        "id": "R06",
        "title": "Funny Cat Reel",
        "description": (
            "A funny cat playing with a toy."
        ),
        "category": "Entertainment",
        "watch": 0.40,
        "liked": False,
        "saved": False,
        "shared": False
    },

    {
        "id": "R07",
        "title": "Latest Technology News",
        "description": (
            "News about a new computer processor, "
            "technology companies and the future of computing."
        ),
        "category": "Tech News",
        "watch": 0.82,
        "liked": True,
        "saved": False,
        "shared": False
    },

    {
        "id": "R08",
        "title": "AI Meme",
        "description": (
            "A funny programming meme about artificial intelligence "
            "and developers using AI tools."
        ),
        "category": "AI",
        "watch": 0.80,
        "liked": True,
        "saved": False,
        "shared": False
    }
]


# ---------------------------------------------------------
# Technology recommendation database
# ---------------------------------------------------------

TECH_REELS = [
    {
        "id": "T01",
        "title": "How Modern Software Systems Scale",
        "description": (
            "Learn how software engineers build scalable applications "
            "using APIs, databases, caching, load balancing and "
            "distributed systems."
        ),
        "category": "HLD",
        "difficulty": "Intermediate",
        "educational": 5,
        "technical": 5,
        "career": 5,
        "hype": 0
    },

    {
        "id": "T02",
        "title": "DSA: How Hash Tables Work",
        "description": (
            "Understand hashing, collisions, lookup operations and "
            "why hash tables are useful in programming and interviews."
        ),
        "category": "DSA",
        "difficulty": "Intermediate",
        "educational": 5,
        "technical": 5,
        "career": 5,
        "hype": 0
    },

    {
        "id": "T03",
        "title": "Java Garbage Collection Explained",
        "description": (
            "Understand Java memory management and garbage collection "
            "inside real Java applications."
        ),
        "category": "Java",
        "difficulty": "Intermediate",
        "educational": 5,
        "technical": 5,
        "career": 4,
        "hype": 0
    },

    {
        "id": "T04",
        "title": "Cybersecurity Basics for Developers",
        "description": (
            "Learn authentication, encryption, common attacks and "
            "how developers build secure applications."
        ),
        "category": "Cybersecurity",
        "difficulty": "Beginner",
        "educational": 5,
        "technical": 5,
        "career": 4,
        "hype": 0
    },

    {
        "id": "T05",
        "title": "Understanding Cloud Computing",
        "description": (
            "Learn how cloud platforms provide computing, storage, "
            "databases and deployment services."
        ),
        "category": "Cloud",
        "difficulty": "Beginner",
        "educational": 5,
        "technical": 4,
        "career": 5,
        "hype": 0
    },

    {
        "id": "T06",
        "title": "How Laptop CPUs Actually Work",
        "description": (
            "Understand CPU cores, clock speed, cache and performance "
            "when choosing hardware for programming."
        ),
        "category": "Hardware",
        "difficulty": "Beginner",
        "educational": 5,
        "technical": 4,
        "career": 3,
        "hype": 0
    },

    {
        "id": "T07",
        "title": "Building Your First AI Agent",
        "description": (
            "Learn the architecture of AI agents including language "
            "models, tools, memory and task planning."
        ),
        "category": "AI",
        "difficulty": "Intermediate",
        "educational": 5,
        "technical": 5,
        "career": 5,
        "hype": 0
    },

    {
        "id": "T08",
        "title": "10 AI Tools That Will Get You a Job",
        "description": (
            "These amazing AI tools will definitely get you a "
            "high-paying job immediately."
        ),
        "category": "Career",
        "difficulty": "Beginner",
        "educational": 1,
        "technical": 1,
        "career": 1,
        "hype": 5
    },

    {
        "id": "T09",
        "title": "REST APIs Explained for Beginners",
        "description": (
            "Understand how frontend applications communicate with "
            "backend services using REST APIs."
        ),
        "category": "Other",
        "difficulty": "Beginner",
        "educational": 5,
        "technical": 5,
        "career": 4,
        "hype": 0
    }
]


# ---------------------------------------------------------
# Engagement calculation
# ---------------------------------------------------------

def engagement_score(reel):

    score = 0

    if reel["watch"] >= 0.80:
        score += 3
    elif reel["watch"] >= 0.50:
        score += 2
    else:
        score -= 2

    if reel["liked"]:
        score += 3

    if reel["saved"]:
        score += 4

    if reel["shared"]:
        score += 4

    return score


# ---------------------------------------------------------
# Semantic recommendation
# ---------------------------------------------------------

def semantic_scores(student_reels, candidates):

    student_text = []

    weights = []

    for reel in student_reels:

        text = (
            reel["title"]
            + ". "
            + reel["description"]
        )

        student_text.append(text)
        weights.append(engagement_score(reel))

    weights = np.array(weights, dtype=float)

    if np.sum(weights) <= 0:
        weights = np.ones(len(weights))

    candidate_text = [
        item["title"] + ". " + item["description"]
        for item in candidates
    ]

    # -----------------------------------------------
    # Preferred method: Sentence Transformer
    # -----------------------------------------------

    if SEMANTIC_AI:

        student_embeddings = semantic_model.encode(
            student_text,
            normalize_embeddings=True
        )

        candidate_embeddings = semantic_model.encode(
            candidate_text,
            normalize_embeddings=True
        )

        profile = np.average(
            student_embeddings,
            axis=0,
            weights=weights
        )

        profile = profile.reshape(1, -1)

        similarities = cosine_similarity(
            profile,
            candidate_embeddings
        )[0]

        return similarities

    # -----------------------------------------------
    # Safe fallback
    # -----------------------------------------------

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    all_text = student_text + candidate_text

    vectors = vectorizer.fit_transform(all_text)

    student_vectors = vectors[:len(student_text)]

    candidate_vectors = vectors[len(student_text):]

    profile = np.average(
        student_vectors.toarray(),
        axis=0,
        weights=weights
    ).reshape(1, -1)

    similarities = cosine_similarity(
        profile,
        candidate_vectors
    )[0]

    return similarities


# ---------------------------------------------------------
# Interest inference
# ---------------------------------------------------------

INTERESTS = {

    "Software Engineering": (
        "software engineering programming developers "
        "coding applications software architecture APIs "
        "coding interviews development"
    ),

    "Artificial Intelligence": (
        "artificial intelligence machine learning "
        "AI agents neural networks generative AI"
    ),

    "Data Structures and Algorithms": (
        "data structures algorithms coding interviews "
        "problem solving competitive programming"
    ),

    "Cybersecurity": (
        "cybersecurity security encryption authentication "
        "ethical hacking networks secure software"
    ),

    "Cloud Computing": (
        "cloud computing deployment servers databases "
        "AWS infrastructure distributed applications"
    ),

    "Hardware Technology": (
        "computer hardware laptop CPU GPU processor "
        "RAM performance technology"
    )
}


def detect_interest(student_reels):

    texts = [
        reel["title"] + ". " + reel["description"]
        for reel in student_reels
    ]

    weights = np.array(
        [engagement_score(reel) for reel in student_reels],
        dtype=float
    )

    if np.sum(weights) <= 0:
        weights = np.ones(len(weights))

    labels = list(INTERESTS.keys())
    descriptions = list(INTERESTS.values())

    if SEMANTIC_AI:

        reel_vectors = semantic_model.encode(
            texts,
            normalize_embeddings=True
        )

        interest_vectors = semantic_model.encode(
            descriptions,
            normalize_embeddings=True
        )

        profile = np.average(
            reel_vectors,
            axis=0,
            weights=weights
        ).reshape(1, -1)

        scores = cosine_similarity(
            profile,
            interest_vectors
        )[0]

    else:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        combined = texts + descriptions

        vectors = vectorizer.fit_transform(
            combined
        )

        reel_vectors = vectors[:len(texts)]
        interest_vectors = vectors[len(texts):]

        profile = np.average(
            reel_vectors.toarray(),
            axis=0,
            weights=weights
        ).reshape(1, -1)

        scores = cosine_similarity(
            profile,
            interest_vectors
        )[0]

    best_index = int(np.argmax(scores))

    best_score = float(scores[best_index])

    if best_score >= 0.50:
        confidence = "High"
    elif best_score >= 0.30:
        confidence = "Medium"
    else:
        confidence = "Low"

    return labels[best_index], confidence, best_score


# ---------------------------------------------------------
# Recommendation engine
# ---------------------------------------------------------

def generate_recommendation(student_reels):

    interest, confidence, interest_score = detect_interest(
        student_reels
    )

    candidates = TECH_REELS.copy()

    similarities = semantic_scores(
        student_reels,
        candidates
    )

    results = []

    for i, reel in enumerate(candidates):

        similarity = float(similarities[i])

        quality = (
            reel["educational"] * 0.15
            + reel["technical"] * 0.10
            + reel["career"] * 0.10
        )

        hype_penalty = reel["hype"] * 0.40

        final_score = (
            similarity * 0.60
            + quality
            - hype_penalty
        )

        results.append({
            "reel": reel,
            "similarity": similarity,
            "score": final_score
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    best = results[0]["reel"]

    # -----------------------------------------------------
    # Evidence
    # -----------------------------------------------------

    strong_reels = [
        reel["title"]
        for reel in student_reels
        if engagement_score(reel) >= 6
    ]

    if len(strong_reels) >= 3:

        evidence = (
            "The student strongly engaged with "
            + ", ".join(strong_reels[:3])
            + ", showing a broader technology/software interest."
        )

    else:

        evidence = (
            "The recommendation is based on the student's "
            "content context and engagement patterns."
        )

    # -----------------------------------------------------
    # Recommendation explanation
    # -----------------------------------------------------

    explanation = (
        f"The student appears interested in {interest}. "
        f"This recommendation expands that interest into "
        f"practical technology knowledge instead of simply "
        f"recommending another Reel with the same keyword."
    )

    return {
        "current_reel": student_reels[-1],
        "interest": interest,
        "why": evidence,
        "recommended": best,
        "why_recommendation": explanation,
        "difficulty": best["difficulty"],
        "confidence": confidence,
        "semantic_ai": SEMANTIC_AI
    }


# ---------------------------------------------------------
# API: sample data
# ---------------------------------------------------------

@app.route("/api/reels", methods=["GET"])
def get_reels():

    return jsonify(REELS)


# ---------------------------------------------------------
# API: recommendation
# ---------------------------------------------------------

@app.route("/api/recommend", methods=["POST"])
def recommend():

    data = request.get_json(silent=True)

    if not data or "reel_ids" not in data:

        return jsonify({
            "error": "Please provide reel_ids."
        }), 400

    selected_ids = data["reel_ids"]

    selected = [
        reel
        for reel in REELS
        if reel["id"] in selected_ids
    ]

    if len(selected) < 2:

        return jsonify({
            "error": "Select at least 2 Reels."
        }), 400

    result = generate_recommendation(selected)

    return jsonify({
        "current_reel": result["current_reel"]["title"],
        "interest_detected": result["interest"],
        "why": result["why"],
        "recommended_tech_reel": result["recommended"]["title"],
        "category": result["recommended"]["category"],
        "why_this_recommendation": result["why_recommendation"],
        "difficulty": result["difficulty"],
        "confidence": result["confidence"],
        "ai_mode": (
            "Semantic AI"
            if result["semantic_ai"]
            else "Fallback semantic ranking"
        )
    })


# ---------------------------------------------------------
# Frontend
# ---------------------------------------------------------

@app.route("/")
def home():

    return send_from_directory(
        "frontend",
        "index.html"
    )


# ---------------------------------------------------------
# Start server
# ---------------------------------------------------------

if __name__ == "__main__":

    print("\n==========================================")
    print("       TECHSCROLL AI RECOMMENDER")
    print("==========================================")

    print(
        "AI Mode:",
        "Semantic AI" if SEMANTIC_AI
        else "Fallback semantic ranking"
    )

    print(
        "Open: http://127.0.0.1:5000"
    )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )