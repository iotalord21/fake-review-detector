"""
Text Preprocessing Utilities
==============================
NLP preprocessing pipeline for fake review detection.
"""

import re
import string

# Comprehensive English stopwords (no NLTK dependency needed)
STOPWORDS = {
    "a","about","above","after","again","against","ain","all","am","an","and","any",
    "are","aren","aren't","as","at","be","because","been","before","being","below",
    "between","both","but","by","can","couldn","couldn't","did","didn","didn't","do",
    "does","doesn","doesn't","doing","don","don't","down","during","each","few","for",
    "from","further","get","had","hadn","hadn't","has","hasn","hasn't","have","haven",
    "haven't","having","he","her","here","hers","herself","him","himself","his","how",
    "i","if","in","into","is","isn","isn't","it","it's","its","itself","just","ll",
    "ma","me","mightn","mightn't","more","most","mustn","mustn't","my","myself","need",
    "needn","needn't","no","nor","not","now","o","of","off","on","once","only","or",
    "other","our","ours","ourselves","out","over","own","re","s","same","shan","shan't",
    "she","she's","should","should've","shouldn","shouldn't","so","some","such","t","than",
    "that","that'll","the","their","theirs","them","themselves","then","there","these",
    "they","this","those","through","to","too","under","until","up","ve","very","was",
    "wasn","wasn't","we","were","weren","weren't","what","when","where","which","while",
    "who","whom","why","will","with","won","won't","wouldn","wouldn't","y","you",
    "you'd","you'll","you're","you've","your","yours","yourself","yourselves"
}


def clean_text(text: str) -> str:
    """Lowercase and remove noise from text."""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)       # Remove URLs
    text = re.sub(r'<.*?>', '', text)                  # Remove HTML tags
    text = re.sub(r'[^a-z\s]', ' ', text)             # Keep only letters
    text = re.sub(r'\s+', ' ', text).strip()           # Normalize whitespace
    return text


def simple_tokenize(text: str) -> list:
    """Simple whitespace tokenizer."""
    return text.split()


def remove_stopwords(tokens: list) -> list:
    """Remove common English stopwords."""
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


def simple_stem(word: str) -> str:
    """Rule-based stemmer (Porter-lite) without NLTK dependency."""
    suffixes = ['ing', 'tion', 'ness', 'ment', 'able', 'ible', 'er', 'est', 'ly', 'ed', 'es', 's']
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word


def preprocess_text(text: str, stem: bool = True) -> str:
    """
    Full preprocessing pipeline:
    1. Clean text
    2. Tokenize
    3. Remove stopwords
    4. Stem (optional)
    Returns a single processed string.
    """
    text = clean_text(text)
    tokens = simple_tokenize(text)
    tokens = remove_stopwords(tokens)
    if stem:
        tokens = [simple_stem(t) for t in tokens]
    return ' '.join(tokens)


def extract_features(text: str) -> dict:
    """
    Extract handcrafted linguistic features for explainability.
    These supplement TF-IDF features.
    """
    original = str(text)
    tokens = original.lower().split()
    
    # Exclamation marks — common in fake reviews
    exclamation_count = original.count('!')
    
    # Capitalized words ratio
    words = original.split()
    cap_ratio = sum(1 for w in words if w.isupper() and len(w) > 1) / max(len(words), 1)
    
    # Average word length
    avg_word_len = sum(len(w) for w in tokens) / max(len(tokens), 1)
    
    # Review length
    review_length = len(tokens)
    
    # Superlatives and intensifiers (common in fake reviews)
    hype_words = {'amazing', 'incredible', 'fantastic', 'wonderful', 'perfect', 'best',
                  'greatest', 'awesome', 'outstanding', 'excellent', 'brilliant',
                  'love', 'loved', 'absolutely', 'definitely', 'highly', 'beyond',
                  'phenomenal', 'sensational', 'extraordinary'}
    hype_count = sum(1 for t in tokens if t in hype_words)
    hype_ratio = hype_count / max(review_length, 1)
    
    # First person pronouns (genuine reviews tend to be more personal)
    first_person = sum(1 for t in tokens if t in {'i', 'my', 'me', 'mine', 'myself', 'we', 'our'})
    first_person_ratio = first_person / max(review_length, 1)
    
    # Repetition score (fake reviews repeat phrases)
    unique_ratio = len(set(tokens)) / max(len(tokens), 1)
    
    return {
        'exclamation_count': exclamation_count,
        'cap_ratio': round(cap_ratio, 4),
        'avg_word_len': round(avg_word_len, 4),
        'review_length': review_length,
        'hype_ratio': round(hype_ratio, 4),
        'first_person_ratio': round(first_person_ratio, 4),
        'unique_word_ratio': round(unique_ratio, 4),
    }


if __name__ == "__main__":
    test_reviews = [
        "This product is absolutely amazing! Best purchase ever! 5 stars!!!",
        "Works as advertised. Took about a week to arrive. Happy with it overall.",
        "I've had this for about 3 months now. Battery drains faster than expected.",
    ]
    
    for review in test_reviews:
        print(f"\nOriginal:   {review[:60]}...")
        print(f"Processed:  {preprocess_text(review)}")
        print(f"Features:   {extract_features(review)}")
