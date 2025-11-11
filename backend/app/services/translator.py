"""
Multi-lingual translation service

Supports Vietnamese and English translations for the recommendation system
"""
from typing import Dict, Optional
import logging
import json
from pathlib import Path

try:
    from googletrans import Translator as GoogleTranslator
    from langdetect import detect
    TRANSLATION_AVAILABLE = True
except ImportError:
    TRANSLATION_AVAILABLE = False
    logging.warning("Translation libraries not available. Install googletrans and langdetect.")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TranslationService:
    """Service for translating UI text and course content"""

    def __init__(self, translations_dir: Optional[Path] = None):
        """
        Args:
            translations_dir: Directory containing translation JSON files
        """
        self.translations_dir = translations_dir or Path(__file__).parent.parent / "translations"
        self.translations_dir.mkdir(parents=True, exist_ok=True)

        self.use_google_translate = TRANSLATION_AVAILABLE
        if self.use_google_translate:
            self.translator = GoogleTranslator()

        # Load translation dictionaries
        self.translations = self._load_translations()

    def _load_translations(self) -> Dict[str, Dict]:
        """Load translation dictionaries from JSON files"""
        translations = {
            'vi': {},
            'en': {}
        }

        for lang in ['vi', 'en']:
            trans_file = self.translations_dir / f"{lang}.json"
            if trans_file.exists():
                with open(trans_file, 'r', encoding='utf-8') as f:
                    translations[lang] = json.load(f)

        # If files don't exist, use defaults
        if not translations['vi']:
            translations['vi'] = self._get_default_vietnamese_translations()
            self._save_translations('vi', translations['vi'])

        if not translations['en']:
            translations['en'] = self._get_default_english_translations()
            self._save_translations('en', translations['en'])

        return translations

    def _save_translations(self, lang: str, data: Dict):
        """Save translations to JSON file"""
        trans_file = self.translations_dir / f"{lang}.json"
        with open(trans_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _get_default_vietnamese_translations(self) -> Dict:
        """Default Vietnamese translations"""
        return {
            # UI Elements
            "app_title": "EduRecommender - Gợi Ý Khóa Học Cá Nhân Hóa",
            "tagline": "Khám Phá Khóa Học Tiếp Theo Với AI",
            "get_recommendations": "Nhận Gợi Ý",
            "try_random_user": "Thử Người Dùng Ngẫu Nhiên",
            "browse_courses": "Duyệt Khóa Học",
            "user_id": "ID Người Dùng",
            "num_recommendations": "Số Lượng Gợi Ý",
            "loading": "Đang tải...",
            "error": "Đã xảy ra lỗi",

            # Stats
            "total_courses": "Tổng Khóa Học",
            "total_users": "Người Dùng Hoạt Động",
            "total_ratings": "Tổng Đánh Giá",
            "avg_rating": "Đánh Giá Trung Bình",

            # User Types
            "new_user": "Người Dùng Mới",
            "moderate_user": "Người Dùng Vừa Phải",
            "active_user": "Người Dùng Tích Cực",

            # Course Info
            "course_title": "Tiêu Đề Khóa Học",
            "subject": "Chủ Đề",
            "level": "Cấp Độ",
            "price": "Giá",
            "subscribers": "Học Viên",
            "reviews": "Đánh Giá",
            "lectures": "Bài Giảng",
            "duration": "Thời Lượng",

            # Levels
            "beginner": "Cơ Bản",
            "intermediate": "Trung Cấp",
            "advanced": "Nâng Cao",

            # Subjects
            "programming": "Lập Trình",
            "data_science": "Khoa Học Dữ Liệu",
            "web_development": "Phát Triển Web",
            "cloud_computing": "Điện Toán Đám Mây",
            "devops": "DevOps",
            "mobile_development": "Phát Triển Mobile",
            "database": "Cơ Sở Dữ Liệu",
            "security": "Bảo Mật",

            # Recommendations
            "your_recommendations": "Khóa Học Gợi Ý Cho Bạn",
            "based_on_preferences": "Dựa trên sở thích và người dùng tương tự",
            "similar_courses": "Khóa Học Tương Tự",
            "no_recommendations": "Không tìm thấy gợi ý cho người dùng này",

            # Scores
            "final_score": "Điểm Cuối",
            "content_score": "Điểm Nội Dung",
            "collaborative_score": "Điểm Cộng Tác",

            # Actions
            "view_details": "Xem Chi Tiết",
            "show_more": "Xem Thêm",
            "close": "Đóng",

            # Messages
            "enter_user_id": "Nhập ID người dùng (vd: 1)",
            "select_subject": "Chọn Chủ Đề",
            "select_level": "Chọn Cấp Độ",
            "all_subjects": "Tất Cả Chủ Đề",
            "all_levels": "Tất Cả Cấp Độ",

            # Footer
            "built_with": "Xây dựng với FastAPI + Hybrid Recommendation Engine",
            "portfolio_project": "Dự Án Portfolio ML"
        }

    def _get_default_english_translations(self) -> Dict:
        """Default English translations"""
        return {
            # UI Elements
            "app_title": "EduRecommender - Personalized Course Recommendations",
            "tagline": "Discover Your Next Course with AI",
            "get_recommendations": "Get Recommendations",
            "try_random_user": "Try Random User",
            "browse_courses": "Browse Courses",
            "user_id": "User ID",
            "num_recommendations": "Number of Recommendations",
            "loading": "Loading...",
            "error": "An error occurred",

            # Stats
            "total_courses": "Total Courses",
            "total_users": "Active Users",
            "total_ratings": "Total Ratings",
            "avg_rating": "Avg Rating",

            # User Types
            "new_user": "New User",
            "moderate_user": "Moderate User",
            "active_user": "Active User",

            # Course Info
            "course_title": "Course Title",
            "subject": "Subject",
            "level": "Level",
            "price": "Price",
            "subscribers": "Subscribers",
            "reviews": "Reviews",
            "lectures": "Lectures",
            "duration": "Duration",

            # Levels
            "beginner": "Beginner",
            "intermediate": "Intermediate",
            "advanced": "Advanced",

            # Subjects
            "programming": "Programming",
            "data_science": "Data Science",
            "web_development": "Web Development",
            "cloud_computing": "Cloud Computing",
            "devops": "DevOps",
            "mobile_development": "Mobile Development",
            "database": "Database",
            "security": "Security",

            # Recommendations
            "your_recommendations": "Your Recommended Courses",
            "based_on_preferences": "Based on your preferences and similar users",
            "similar_courses": "Similar Courses",
            "no_recommendations": "No recommendations found for this user",

            # Scores
            "final_score": "Final Score",
            "content_score": "Content Score",
            "collaborative_score": "Collaborative Score",

            # Actions
            "view_details": "View Details",
            "show_more": "Show More",
            "close": "Close",

            # Messages
            "enter_user_id": "Enter user ID (e.g., 1)",
            "select_subject": "Select Subject",
            "select_level": "Select Level",
            "all_subjects": "All Subjects",
            "all_levels": "All Levels",

            # Footer
            "built_with": "Built with FastAPI + Hybrid Recommendation Engine",
            "portfolio_project": "ML Portfolio Project"
        }

    def get_text(self, key: str, lang: str = 'en') -> str:
        """
        Get translated text for a key

        Args:
            key: Translation key
            lang: Language code ('vi' or 'en')

        Returns:
            Translated text
        """
        if lang not in self.translations:
            lang = 'en'

        return self.translations[lang].get(key, key)

    def translate_text(self, text: str, target_lang: str = 'vi',
                      source_lang: str = 'auto') -> str:
        """
        Translate text using Google Translate API

        Args:
            text: Text to translate
            target_lang: Target language code
            source_lang: Source language code ('auto' for auto-detect)

        Returns:
            Translated text
        """
        if not self.use_google_translate:
            logger.warning("Google Translate not available")
            return text

        try:
            result = self.translator.translate(text, dest=target_lang, src=source_lang)
            return result.text
        except Exception as e:
            logger.error(f"Translation error: {e}")
            return text

    def detect_language(self, text: str) -> str:
        """
        Detect language of text

        Args:
            text: Text to analyze

        Returns:
            Language code
        """
        if not TRANSLATION_AVAILABLE:
            return 'en'

        try:
            return detect(text)
        except Exception:
            return 'en'

    def translate_course(self, course: Dict, target_lang: str = 'vi') -> Dict:
        """
        Translate course information

        Args:
            course: Course dictionary
            target_lang: Target language

        Returns:
            Translated course dictionary
        """
        if not self.use_google_translate or target_lang == 'en':
            return course

        translated = course.copy()

        # Translate specific fields
        fields_to_translate = ['course_title', 'description', 'subject']

        for field in fields_to_translate:
            if field in translated and translated[field]:
                try:
                    translated[field] = self.translate_text(
                        str(translated[field]),
                        target_lang=target_lang
                    )
                except Exception as e:
                    logger.error(f"Error translating {field}: {e}")

        return translated

    def get_ui_translations(self, lang: str = 'en') -> Dict:
        """
        Get all UI translations for a language

        Args:
            lang: Language code

        Returns:
            Dictionary of all translations
        """
        if lang not in self.translations:
            lang = 'en'

        return self.translations[lang].copy()


# Global translation service instance
translation_service = TranslationService()


def get_translator() -> TranslationService:
    """Get global translation service instance"""
    return translation_service
