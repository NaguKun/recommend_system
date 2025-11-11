"""
API route handlers for the recommendation system
"""
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)

router = APIRouter()


# Request/Response models
class RecommendationRequest(BaseModel):
    user_id: int
    top_k: int = 10
    exclude_rated: bool = True


class CourseResponse(BaseModel):
    course_id: int
    course_title: str
    subject: Optional[str] = None
    level: Optional[str] = None
    price: Optional[float] = None
    subscribers: Optional[int] = None
    num_reviews: Optional[int] = None


class RecommendationResponse(BaseModel):
    course_id: int
    course_title: str
    subject: Optional[str] = None
    level: Optional[str] = None
    final_score: float
    content_score: float
    collaborative_score: float


class UserStatsResponse(BaseModel):
    user_id: int
    num_ratings: int
    avg_rating: float
    user_type: str


# Global recommender instance (will be initialized in main.py)
recommender = None


def set_recommender(rec):
    """Set the global recommender instance"""
    global recommender
    recommender = rec


@router.get("/")
async def root():
    """API health check"""
    return {
        "message": "EduRecommender API",
        "status": "running",
        "version": "1.0.0"
    }


@router.get("/api/recommendations/{user_id}", response_model=List[RecommendationResponse])
async def get_recommendations(
    user_id: int,
    top_k: int = Query(10, ge=1, le=50),
    exclude_rated: bool = True
):
    """
    Get personalized course recommendations for a user

    Args:
        user_id: User ID
        top_k: Number of recommendations (1-50)
        exclude_rated: Exclude courses already rated by user

    Returns:
        List of recommended courses with scores
    """
    if recommender is None or not recommender.is_fitted:
        raise HTTPException(status_code=503, detail="Recommender not initialized")

    try:
        recommendations = recommender.recommend(
            user_id=user_id,
            top_k=top_k,
            exclude_rated=exclude_rated
        )
        return recommendations

    except Exception as e:
        logger.error(f"Error generating recommendations: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/recommendations", response_model=List[RecommendationResponse])
async def get_recommendations_post(request: RecommendationRequest):
    """
    Get personalized course recommendations (POST version)

    Useful for more complex request bodies in the future
    """
    if recommender is None or not recommender.is_fitted:
        raise HTTPException(status_code=503, detail="Recommender not initialized")

    try:
        recommendations = recommender.recommend(
            user_id=request.user_id,
            top_k=request.top_k,
            exclude_rated=request.exclude_rated
        )
        return recommendations

    except Exception as e:
        logger.error(f"Error generating recommendations: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/courses/{course_id}")
async def get_course(course_id: int):
    """
    Get detailed information about a specific course

    Args:
        course_id: Course ID

    Returns:
        Course details
    """
    if recommender is None:
        raise HTTPException(status_code=503, detail="Recommender not initialized")

    try:
        course = recommender.get_course_details(course_id)

        if course is None:
            raise HTTPException(status_code=404, detail="Course not found")

        return course

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching course: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/similar-courses/{course_id}")
async def get_similar_courses(
    course_id: int,
    top_k: int = Query(10, ge=1, le=50)
):
    """
    Find courses similar to a given course (content-based)

    Args:
        course_id: Course ID
        top_k: Number of similar courses

    Returns:
        List of similar courses with similarity scores
    """
    if recommender is None:
        raise HTTPException(status_code=503, detail="Recommender not initialized")

    try:
        similar_courses = recommender.get_similar_courses(course_id, top_k)
        return similar_courses

    except Exception as e:
        logger.error(f"Error finding similar courses: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/users")
async def get_users(limit: int = Query(100, ge=1, le=500)):
    """
    Get list of all users

    Args:
        limit: Maximum number of users to return

    Returns:
        List of user IDs
    """
    if recommender is None:
        raise HTTPException(status_code=503, detail="Recommender not initialized")

    try:
        user_ids = recommender.ratings_df['user_id'].unique()[:limit].tolist()
        return {"users": user_ids, "total": len(user_ids)}

    except Exception as e:
        logger.error(f"Error fetching users: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/users/{user_id}/stats", response_model=UserStatsResponse)
async def get_user_stats(user_id: int):
    """
    Get statistics about a user's rating history

    Args:
        user_id: User ID

    Returns:
        User statistics
    """
    if recommender is None:
        raise HTTPException(status_code=503, detail="Recommender not initialized")

    try:
        stats = recommender.get_user_stats(user_id)
        return stats

    except Exception as e:
        logger.error(f"Error fetching user stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/users/{user_id}/history")
async def get_user_history(user_id: int):
    """
    Get a user's rating history

    Args:
        user_id: User ID

    Returns:
        List of courses rated by the user
    """
    if recommender is None:
        raise HTTPException(status_code=503, detail="Recommender not initialized")

    try:
        user_ratings = recommender.ratings_df[
            recommender.ratings_df['user_id'] == user_id
        ]

        if user_ratings.empty:
            return {"user_id": user_id, "ratings": []}

        # Merge with course info
        history = []
        for _, row in user_ratings.iterrows():
            course_info = recommender._get_course_info(row['course_id'])
            course_info['rating'] = int(row['rating'])
            history.append(course_info)

        return {
            "user_id": user_id,
            "ratings": history,
            "total": len(history)
        }

    except Exception as e:
        logger.error(f"Error fetching user history: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/courses")
async def get_all_courses(
    subject: Optional[str] = None,
    level: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200)
):
    """
    Get list of all courses with optional filters

    Args:
        subject: Filter by subject
        level: Filter by level
        limit: Maximum number of courses

    Returns:
        List of courses
    """
    if recommender is None:
        raise HTTPException(status_code=503, detail="Recommender not initialized")

    try:
        courses = recommender.courses_df.copy()

        # Apply filters
        if subject:
            courses = courses[courses['subject'].str.lower() == subject.lower()]

        if level:
            courses = courses[courses['level'].str.lower() == level.lower()]

        # Limit results
        courses = courses.head(limit)

        # Remove large fields
        courses = courses.drop(columns=['combined_text'], errors='ignore')

        return {
            "courses": courses.to_dict(orient='records'),
            "total": len(courses)
        }

    except Exception as e:
        logger.error(f"Error fetching courses: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/stats")
async def get_system_stats():
    """
    Get system statistics

    Returns:
        System metrics
    """
    if recommender is None:
        raise HTTPException(status_code=503, detail="Recommender not initialized")

    try:
        return {
            "total_courses": len(recommender.courses_df),
            "total_users": recommender.ratings_df['user_id'].nunique(),
            "total_ratings": len(recommender.ratings_df),
            "avg_rating": round(recommender.ratings_df['rating'].mean(), 2),
            "content_weight": recommender.content_weight,
            "collaborative_weight": recommender.collaborative_weight,
            "subjects": recommender.courses_df['subject'].unique().tolist(),
            "levels": recommender.courses_df['level'].unique().tolist()
        }

    except Exception as e:
        logger.error(f"Error fetching stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))
