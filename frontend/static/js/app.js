// EduRecommender Frontend JavaScript

class EduRecommender {
    constructor() {
        this.apiUrl = window.location.origin;
        this.currentUserId = null;
        this.systemStats = null;

        this.init();
    }

    init() {
        this.loadSystemStats();
        this.setupEventListeners();
        this.loadFilters();
    }

    // Setup Event Listeners
    setupEventListeners() {
        document.getElementById('getRecommendationsBtn').addEventListener('click', () => {
            this.getRecommendations();
        });

        document.getElementById('randomUserBtn').addEventListener('click', () => {
            this.getRandomUser();
        });

        document.getElementById('browseCourses').addEventListener('click', () => {
            this.browseCourses();
        });

        document.getElementById('modalClose').addEventListener('click', () => {
            this.closeModal();
        });

        // Close modal on outside click
        document.getElementById('courseModal').addEventListener('click', (e) => {
            if (e.target.id === 'courseModal') {
                this.closeModal();
            }
        });
    }

    // API Calls
    async loadSystemStats() {
        try {
            const response = await fetch(`${this.apiUrl}/api/stats`);
            const data = await response.json();

            this.systemStats = data;

            document.getElementById('totalCourses').textContent = data.total_courses.toLocaleString();
            document.getElementById('totalUsers').textContent = data.total_users.toLocaleString();
            document.getElementById('totalRatings').textContent = data.total_ratings.toLocaleString();
            document.getElementById('avgRating').textContent = data.avg_rating.toFixed(1) + ' ⭐';

        } catch (error) {
            console.error('Error loading system stats:', error);
        }
    }

    async loadFilters() {
        if (!this.systemStats) {
            setTimeout(() => this.loadFilters(), 500);
            return;
        }

        const subjectFilter = document.getElementById('subjectFilter');
        const levelFilter = document.getElementById('levelFilter');

        // Populate subject filter
        this.systemStats.subjects.forEach(subject => {
            const option = document.createElement('option');
            option.value = subject;
            option.textContent = subject;
            subjectFilter.appendChild(option);
        });

        // Populate level filter
        this.systemStats.levels.forEach(level => {
            const option = document.createElement('option');
            option.value = level;
            option.textContent = level;
            levelFilter.appendChild(option);
        });
    }

    async getRecommendations() {
        const userIdInput = document.getElementById('userIdInput');
        const topKInput = document.getElementById('topKInput');

        const userId = parseInt(userIdInput.value);
        const topK = parseInt(topKInput.value);

        if (!userId || userId < 1) {
            this.showError('Please enter a valid user ID');
            return;
        }

        if (!topK || topK < 1 || topK > 20) {
            this.showError('Number of recommendations must be between 1 and 20');
            return;
        }

        this.currentUserId = userId;
        this.showLoading(true);
        this.hideError();

        try {
            // Get user stats
            const statsResponse = await fetch(`${this.apiUrl}/api/users/${userId}/stats`);
            if (!statsResponse.ok) {
                throw new Error('User not found');
            }
            const userStats = await statsResponse.json();
            this.displayUserStats(userStats);

            // Get recommendations
            const recResponse = await fetch(
                `${this.apiUrl}/api/recommendations/${userId}?top_k=${topK}`
            );

            if (!recResponse.ok) {
                throw new Error('Failed to get recommendations');
            }

            const recommendations = await recResponse.json();
            this.displayRecommendations(recommendations);

        } catch (error) {
            console.error('Error:', error);
            this.showError(error.message || 'Failed to load recommendations');
        } finally {
            this.showLoading(false);
        }
    }

    async getRandomUser() {
        try {
            const response = await fetch(`${this.apiUrl}/api/users?limit=100`);
            const data = await response.json();

            if (data.users && data.users.length > 0) {
                const randomUser = data.users[Math.floor(Math.random() * data.users.length)];
                document.getElementById('userIdInput').value = randomUser;
                this.getRecommendations();
            }

        } catch (error) {
            console.error('Error getting random user:', error);
            this.showError('Failed to get random user');
        }
    }

    async browseCourses() {
        const subject = document.getElementById('subjectFilter').value;
        const level = document.getElementById('levelFilter').value;

        this.showLoading(true);

        try {
            let url = `${this.apiUrl}/api/courses?limit=20`;
            if (subject) url += `&subject=${encodeURIComponent(subject)}`;
            if (level) url += `&level=${encodeURIComponent(level)}`;

            const response = await fetch(url);
            const data = await response.json();

            this.displayCourses(data.courses);

        } catch (error) {
            console.error('Error browsing courses:', error);
            this.showError('Failed to load courses');
        } finally {
            this.showLoading(false);
        }
    }

    async getCourseDetails(courseId) {
        try {
            const response = await fetch(`${this.apiUrl}/api/courses/${courseId}`);
            const course = await response.json();

            // Get similar courses
            const similarResponse = await fetch(`${this.apiUrl}/api/similar-courses/${courseId}?top_k=5`);
            const similarCourses = await similarResponse.json();

            this.displayCourseModal(course, similarCourses);

        } catch (error) {
            console.error('Error getting course details:', error);
        }
    }

    // Display Functions
    displayUserStats(stats) {
        const userStatsSection = document.getElementById('userStatsSection');
        const userTypeBadge = document.getElementById('userTypeBadge');
        const userStatsText = document.getElementById('userStatsText');

        userStatsSection.style.display = 'block';

        userTypeBadge.textContent = stats.user_type;
        userTypeBadge.className = `user-badge ${stats.user_type}`;

        userStatsText.textContent =
            `${stats.num_ratings} ratings | Avg: ${stats.avg_rating}⭐ | Range: ${stats.min_rating}-${stats.max_rating}`;
    }

    displayRecommendations(recommendations) {
        const section = document.getElementById('recommendationsSection');
        const grid = document.getElementById('recommendationsGrid');

        section.style.display = 'block';
        grid.innerHTML = '';

        if (recommendations.length === 0) {
            grid.innerHTML = '<p>No recommendations found for this user.</p>';
            return;
        }

        recommendations.forEach((course, index) => {
            const card = this.createCourseCard(course, true, index + 1);
            grid.appendChild(card);
        });

        // Scroll to recommendations
        section.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    displayCourses(courses) {
        const grid = document.getElementById('coursesGrid');
        grid.innerHTML = '';

        if (courses.length === 0) {
            grid.innerHTML = '<p>No courses found matching the filters.</p>';
            return;
        }

        courses.forEach(course => {
            const card = this.createCourseCard(course, false);
            grid.appendChild(card);
        });
    }

    createCourseCard(course, showScores = false, rank = null) {
        const card = document.createElement('div');
        card.className = 'course-card';
        card.onclick = () => this.getCourseDetails(course.course_id);

        let html = '';

        if (rank) {
            html += `<div style="font-weight: 700; color: var(--primary-color); margin-bottom: 0.5rem;">#${rank}</div>`;
        }

        html += `
            <div class="course-title">${this.escapeHtml(course.course_title)}</div>
            <div class="course-meta">
                ${course.subject ? `<span class="course-tag tag-subject">${this.escapeHtml(course.subject)}</span>` : ''}
                ${course.level ? `<span class="course-tag tag-level">${this.escapeHtml(course.level)}</span>` : ''}
            </div>
            <div class="course-stats">
                ${course.subscribers ? `<span>👥 ${this.formatNumber(course.subscribers)}</span>` : ''}
                ${course.num_reviews ? `<span>⭐ ${this.formatNumber(course.num_reviews)} reviews</span>` : ''}
                ${course.price ? `<span>💰 $${course.price}</span>` : ''}
            </div>
        `;

        if (showScores) {
            html += `
                <div class="course-scores">
                    <div class="score-item">
                        <div class="score-label">Final</div>
                        <div class="score-value">${(course.final_score * 100).toFixed(0)}%</div>
                    </div>
                    <div class="score-item">
                        <div class="score-label">Content</div>
                        <div class="score-value">${(course.content_score * 100).toFixed(0)}%</div>
                    </div>
                    <div class="score-item">
                        <div class="score-label">Collab</div>
                        <div class="score-value">${(course.collaborative_score * 100).toFixed(0)}%</div>
                    </div>
                </div>
            `;
        }

        card.innerHTML = html;
        return card;
    }

    displayCourseModal(course, similarCourses) {
        const modal = document.getElementById('courseModal');
        const details = document.getElementById('courseDetails');

        let html = `
            <h2>${this.escapeHtml(course.course_title)}</h2>
            <div class="course-meta" style="margin: 1rem 0;">
                ${course.subject ? `<span class="course-tag tag-subject">${this.escapeHtml(course.subject)}</span>` : ''}
                ${course.level ? `<span class="course-tag tag-level">${this.escapeHtml(course.level)}</span>` : ''}
            </div>

            <div class="course-stats" style="margin: 1.5rem 0;">
                ${course.subscribers ? `<span>👥 ${this.formatNumber(course.subscribers)} subscribers</span>` : ''}
                ${course.num_reviews ? `<span>⭐ ${this.formatNumber(course.num_reviews)} reviews</span>` : ''}
                ${course.num_lectures ? `<span>📚 ${course.num_lectures} lectures</span>` : ''}
                ${course.content_duration ? `<span>⏱️ ${course.content_duration} hours</span>` : ''}
            </div>

            ${course.price ? `<div style="font-size: 1.5rem; font-weight: 700; color: var(--primary-color); margin: 1rem 0;">$${course.price}</div>` : ''}

            ${course.description ? `<div style="margin: 1.5rem 0;"><h3>Description</h3><p>${this.escapeHtml(course.description)}</p></div>` : ''}
        `;

        if (similarCourses && similarCourses.length > 0) {
            html += '<div style="margin-top: 2rem;"><h3>Similar Courses</h3><ul style="margin-top: 1rem;">';
            similarCourses.forEach(similar => {
                html += `
                    <li style="margin: 0.5rem 0; cursor: pointer; color: var(--primary-color);"
                        onclick="app.getCourseDetails(${similar.course_id})">
                        ${this.escapeHtml(similar.course_title)}
                        <span style="color: var(--text-secondary);">(${(similar.similarity_score * 100).toFixed(0)}% similar)</span>
                    </li>
                `;
            });
            html += '</ul></div>';
        }

        details.innerHTML = html;
        modal.style.display = 'flex';
    }

    closeModal() {
        document.getElementById('courseModal').style.display = 'none';
    }

    // Utility Functions
    showLoading(show) {
        document.getElementById('loadingSpinner').style.display = show ? 'block' : 'none';
    }

    showError(message) {
        const errorDiv = document.getElementById('errorMessage');
        const errorText = document.getElementById('errorText');

        errorText.textContent = message;
        errorDiv.style.display = 'flex';

        setTimeout(() => this.hideError(), 5000);
    }

    hideError() {
        document.getElementById('errorMessage').style.display = 'none';
    }

    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    formatNumber(num) {
        if (num >= 1000000) {
            return (num / 1000000).toFixed(1) + 'M';
        } else if (num >= 1000) {
            return (num / 1000).toFixed(1) + 'K';
        }
        return num.toString();
    }
}

// Initialize app
const app = new EduRecommender();
