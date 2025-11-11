# Deployment Guide

Complete guide for deploying EduRecommender to various platforms.

## Table of Contents

1. [Docker Deployment](#docker-deployment)
2. [Heroku Deployment](#heroku-deployment)
3. [AWS Deployment](#aws-deployment)
4. [Production Considerations](#production-considerations)

---

## Docker Deployment

### Prerequisites
- Docker installed
- Docker Compose installed

### Quick Start

```bash
# Build and run
docker-compose up -d

# Check logs
docker-compose logs -f

# Stop
docker-compose down
```

### Services

The `docker-compose.yml` includes:
- **web**: Main application (FastAPI)
- **redis**: Caching layer for real-time learning
- **postgres**: Database (optional)

### Configuration

Edit `docker-compose.yml` to configure:

```yaml
environment:
  - CONTENT_WEIGHT=0.3
  - COLLABORATIVE_WEIGHT=0.7
  - REDIS_HOST=redis
  - MIN_RATINGS_PER_USER=5
```

### Custom Domain

```nginx
# nginx.conf
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

---

## Heroku Deployment

### Prerequisites
- Heroku account
- Heroku CLI installed

### Step-by-Step

#### 1. Login
```bash
heroku login
```

#### 2. Create App
```bash
heroku create your-app-name
```

#### 3. Add Buildpacks
```bash
heroku buildpacks:add heroku/python
```

#### 4. Add Add-ons
```bash
# Redis for caching
heroku addons:create heroku-redis:hobby-dev

# PostgreSQL for data
heroku addons:create heroku-postgresql:hobby-dev
```

#### 5. Configure Environment
```bash
heroku config:set CONTENT_WEIGHT=0.3
heroku config:set COLLABORATIVE_WEIGHT=0.7
heroku config:set MIN_RATINGS_PER_USER=5
```

#### 6. Deploy
```bash
git push heroku main
```

#### 7. Scale
```bash
# Scale web dyno
heroku ps:scale web=1

# For production, upgrade dyno type
heroku ps:type web=standard-1x
```

#### 8. View Logs
```bash
heroku logs --tail
```

#### 9. Open App
```bash
heroku open
```

### Using Heroku Button

Add to your GitHub README:

```markdown
[![Deploy](https://www.herokucdn.com/deploy/button.svg)](https://heroku.com/deploy)
```

### Cost Estimates (Monthly)

| Tier | Dynos | Add-ons | Total |
|------|-------|---------|-------|
| Free | Free (550 hrs) | Free | $0 |
| Hobby | $7 | $16 (Redis + Postgres) | $23 |
| Standard | $25 | $50 (Premium) | $75 |
| Production | $250+ | $200+ | $450+ |

---

## AWS Deployment

### Option 1: CloudFormation (Infrastructure as Code)

#### 1. Prepare AWS CLI
```bash
# Install AWS CLI
pip install awscli

# Configure
aws configure
```

#### 2. Create Key Pair
```bash
aws ec2 create-key-pair --key-name edurecommender-key --query 'KeyMaterial' --output text > edurecommender-key.pem
chmod 400 edurecommender-key.pem
```

#### 3. Deploy Stack
```bash
aws cloudformation create-stack \
  --stack-name edurecommender \
  --template-body file://deploy/aws/cloudformation-template.yaml \
  --parameters ParameterKey=KeyName,ParameterValue=edurecommender-key \
               ParameterKey=InstanceType,ParameterValue=t3.medium \
  --capabilities CAPABILITY_IAM
```

#### 4. Monitor Deployment
```bash
aws cloudformation describe-stacks --stack-name edurecommender --query 'Stacks[0].StackStatus'
```

#### 5. Get Outputs
```bash
aws cloudformation describe-stacks \
  --stack-name edurecommender \
  --query 'Stacks[0].Outputs'
```

### Option 2: EC2 Manual Setup

#### 1. Launch EC2 Instance
- AMI: Amazon Linux 2 or Ubuntu 20.04
- Instance Type: t3.medium (or larger)
- Security Group: Open ports 22, 80, 443, 8000

#### 2. SSH into Instance
```bash
ssh -i edurecommender-key.pem ec2-user@<public-ip>
```

#### 3. Install Dependencies
```bash
# Update system
sudo yum update -y  # Amazon Linux
# or
sudo apt update && sudo apt upgrade -y  # Ubuntu

# Install Docker
sudo yum install -y docker  # Amazon Linux
# or
sudo apt install -y docker.io  # Ubuntu

# Start Docker
sudo systemctl start docker
sudo systemctl enable docker
sudo usermod -a -G docker $USER

# Install Docker Compose
sudo curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose
```

#### 4. Clone and Deploy
```bash
# Clone repository
git clone <your-repo-url>
cd Recommend_system

# Deploy
docker-compose up -d
```

#### 5. Setup Nginx (Optional)
```bash
# Install Nginx
sudo yum install -y nginx  # Amazon Linux
# or
sudo apt install -y nginx  # Ubuntu

# Configure
sudo nano /etc/nginx/sites-available/edurecommender

# Add configuration:
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }
}

# Enable and restart
sudo ln -s /etc/nginx/sites-available/edurecommender /etc/nginx/sites-enabled/
sudo systemctl restart nginx
```

#### 6. Setup SSL (Let's Encrypt)
```bash
# Install Certbot
sudo yum install -y certbot python3-certbot-nginx
# or
sudo apt install -y certbot python3-certbot-nginx

# Get certificate
sudo certbot --nginx -d your-domain.com
```

### Option 3: AWS Elastic Beanstalk

#### 1. Initialize
```bash
pip install awsebcli
eb init -p python-3.10 edurecommender
```

#### 2. Create Environment
```bash
eb create edurecommender-env
```

#### 3. Deploy
```bash
eb deploy
```

#### 4. Open
```bash
eb open
```

### Option 4: AWS ECS (Container Service)

See AWS ECS documentation for containerized deployment.

### AWS Cost Estimates (Monthly)

| Service | Configuration | Cost |
|---------|--------------|------|
| EC2 (t3.medium) | 730 hrs/month | $30 |
| RDS (db.t3.micro) | PostgreSQL | $15 |
| ElastiCache | Redis | $15 |
| Data Transfer | 100 GB | $9 |
| **Total** | | **~$70/month** |

---

## Production Considerations

### 1. Database Migration

```bash
# Install Alembic
pip install alembic

# Initialize migrations
alembic init migrations

# Create migration
alembic revision --autogenerate -m "initial"

# Apply migrations
alembic upgrade head
```

### 2. Environment Variables

Create `.env` file (never commit to git):

```bash
# Database
DATABASE_URL=postgresql://user:pass@host:5432/db

# Redis
REDIS_HOST=your-redis-host
REDIS_PORT=6379
REDIS_PASSWORD=your-password

# Model Configuration
CONTENT_WEIGHT=0.3
COLLABORATIVE_WEIGHT=0.7

# Security
SECRET_KEY=your-secret-key
ALLOWED_HOSTS=your-domain.com,www.your-domain.com
```

### 3. Logging and Monitoring

#### Application Logging
```python
# Use structured logging
import logging.config

LOGGING_CONFIG = {
    'version': 1,
    'handlers': {
        'file': {
            'class': 'logging.handlers.RotatingFileHandler',
            'filename': 'app.log',
            'maxBytes': 10485760,  # 10MB
            'backupCount': 5,
        },
    },
    'loggers': {
        'app': {
            'handlers': ['file'],
            'level': 'INFO',
        },
    },
}
```

#### Prometheus Metrics
```python
from prometheus_client import Counter, Histogram

request_count = Counter('requests_total', 'Total requests')
request_duration = Histogram('request_duration_seconds', 'Request duration')
```

### 4. Security

#### HTTPS/SSL
Always use HTTPS in production. Use Let's Encrypt for free certificates.

#### CORS Configuration
```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://your-domain.com"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
```

#### Rate Limiting
```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.get("/api/recommendations/{user_id}")
@limiter.limit("10/minute")
async def get_recommendations(user_id: int):
    ...
```

### 5. Performance Optimization

#### Caching Strategy
```python
# Cache frequently accessed data
from functools import lru_cache

@lru_cache(maxsize=1000)
def get_course_details(course_id: int):
    ...
```

#### Database Connection Pooling
```python
from sqlalchemy import create_engine
from sqlalchemy.pool import QueuePool

engine = create_engine(
    DATABASE_URL,
    poolclass=QueuePool,
    pool_size=10,
    max_overflow=20,
)
```

#### Async Operations
```python
# Use async for I/O operations
import asyncio

async def batch_recommendations(user_ids: List[int]):
    tasks = [get_recommendations(uid) for uid in user_ids]
    return await asyncio.gather(*tasks)
```

### 6. Backup Strategy

#### Database Backups
```bash
# Automated daily backups
0 2 * * * pg_dump -U user dbname | gzip > /backups/db_$(date +\%Y\%m\%d).sql.gz
```

#### Model Backups
```python
# Save models with versioning
model.save(f"models/hybrid_v{version}_{datetime.now().strftime('%Y%m%d')}.pkl")
```

### 7. CI/CD Pipeline

#### GitHub Actions Example
```yaml
name: Deploy

on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Deploy to Heroku
        uses: akhileshns/heroku-deploy@v3.12.12
        with:
          heroku_api_key: ${{secrets.HEROKU_API_KEY}}
          heroku_app_name: "your-app-name"
          heroku_email: "your-email@example.com"
```

### 8. Health Checks

```python
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "database": check_database(),
        "redis": check_redis(),
        "model": check_model_loaded()
    }
```

### 9. Scaling Strategies

#### Horizontal Scaling
- Use load balancer (AWS ALB, Nginx)
- Stateless application design
- Shared Redis/Database

#### Vertical Scaling
- Increase instance size
- More CPU/RAM for model training

#### Caching Layer
- Redis for recommendations
- CDN for static assets

---

## Troubleshooting

### Common Issues

#### 1. Port Already in Use
```bash
# Find and kill process
lsof -i :8000
kill -9 <PID>
```

#### 2. Docker Permission Denied
```bash
sudo usermod -a -G docker $USER
newgrp docker
```

#### 3. Out of Memory
```bash
# Increase Docker memory limit
docker update --memory 4g <container_id>
```

#### 4. Slow Recommendations
- Enable Redis caching
- Increase worker processes
- Use CDN for static files

---

## Support

For deployment issues:
1. Check logs: `docker-compose logs -f`
2. Review [SETUP.md](SETUP.md)
3. Check [GitHub Issues](https://github.com/yourusername/edurecommender/issues)
