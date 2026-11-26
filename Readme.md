
# HealthSecure 🏥

### An Intelligent Healthcare Data Protection Framework

HealthSecure is a Python-based healthcare cybersecurity
prototype designed to protect Electronic Health Records
(EHR) using encryption, Role-Based Access Control (RBAC),
integrity verification, audit logging and machine learning.

## Features

- Secure user authentication
- Role-Based Access Control
- Patient data encryption using Fernet
- Password hashing
- SHA-256 integrity verification
- Audit logging
- Isolation Forest anomaly detection
- Healthcare security dashboard

## Technology Stack

- Python
- Flask
- SQLite
- Flask-SQLAlchemy
- Cryptography
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- HTML, CSS and Bootstrap

## Project Structure

```text
HealthSecure/
├── app.py
├── requirements.txt
├── templates/
├── static/
├── instance/
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/HealthSecure.git
cd HealthSecure
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` file with your own
SECRET_KEY and FERNET_KEY.

Run the application:

```bash
python app.py
```

Open:

http://127.0.0.1:5000

## Security Notice

This project is an academic prototype using synthetic
healthcare records. It is not intended for production
use or real patient information.

## Future Enhancements

- Advanced anomaly detection
- Multi-factor authentication
- Enhanced audit monitoring
- Secure key management
- Performance evaluation

## Author

Gunja [Your Surname]

Thapar Institute of Engineering and Technology
s