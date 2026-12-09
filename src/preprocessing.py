import re
import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')


def clean_text(text):
    """
    Clean text by removing:
    - HTML tags (like <br />)
    - URLs
    - Special characters
    - Punctuation
    - Numbers
    - Convert to lowercase
    """
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation, special characters, AND numbers
    # Keep only: lowercase letters (a-z) and spaces
    text = re.sub(r'[^a-z\s]', '', text)

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def tokenize_text(text):
    """
    Split cleaned text into individual words (tokens)
    """
    return word_tokenize(text)


def remove_stopwords(tokens):
    """
    Remove common English stopwords (the, a, an, is, etc.)
    and keep only tokens with length > 1
    """
    stop_words = set(stopwords.words('english'))
    return [token for token in tokens if token not in stop_words and len(token) > 1]


def preprocess_text(text):
    """
    Complete preprocessing pipeline:
    1. Clean text (remove HTML, URLs, numbers, special chars)
    2. Tokenize (split into words)
    3. Remove stopwords

    Args:
        text (str): Raw text

    Returns:
        list: List of preprocessed tokens
    """
    cleaned = clean_text(text)
    tokens = tokenize_text(cleaned)
    filtered = remove_stopwords(tokens)
    return filtered
