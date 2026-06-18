
import os
import re
import json
import csv
import numpy as np
from datetime import datetime, timedelta
import random

from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import cross_val_score

from transactions import (
    TransactionManager,
    normalize_date_time,
    extract_party_size,
    extract_phone,
)
# CONFIG

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_FILE = os.path.join(BASE_DIR, "space_dataset.csv")
SESSION_FILE = os.path.join(BASE_DIR, "session.json")
BOOKINGS_FILE = os.path.join(BASE_DIR, "books.json")
CONFIDENCE_THRESHOLD = 0.4  # tuned for small-ish dataset

#session
def load_session():
    if os.path.exists(SESSION_FILE):
        try:
            with open(SESSION_FILE, "r", encoding="utf8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_session(session):
    with open(SESSION_FILE, "w", encoding="utf8") as f:
        json.dump(session, f, indent=2)

def is_cancel_command(text: str) -> bool:

    #Check whether the user wants to abort the current transaction
    t = text.strip().lower()
    return t in ["quit", "exit", "cancel", "stop", "back"]



#name handling and so on

NON_NAME_WORDS = set([
    "hungry", "tired", "okay", "well", "fine", "yes", "no", "sure",
    "thanks", "thank", "goodbye", "bye", "hello", "hi", "restaurant",
    "table", "booking", "book", "reserve", "tonight", "dinner",
    "lunch", "breakfast"
])

NAME_PATTERNS = [
    r"\bmy name is\s+(.+)$",
    r"\bcall me\s+(.+)$",
    r"\bi am called\s+(.+)$",
    r"\bi'm called\s+(.+)$",
    r"^\s*i'm\s+(.+)$",
    r"^\s*i am\s+(.+)$"
]


def is_pure_greeting(text: str) -> bool:
#return True only if the whole user message is a simple greeting
    t = text.strip().lower()
    simple_greetings = [
        "hi", "hello", "hey", "yo", "good morning", "good evening",
    ]
    return t in simple_greetings


def clean_name_candidate(text):
    text = text.strip()
    text = re.sub(r"[.!?]+$", "", text)
    text = re.sub(r"^(the|a|an)\s+", "", text, flags=re.I)
    return text.strip()


def looks_like_name(candidate):
    if not candidate:
        return False
    words = candidate.split()

    if len(words) > 4:
        return False
    
    if not any(re.search(r"[A-Za-z]", w) for w in words):
        return False
    if any(re.search(r"\d", w) for w in words):
        return False
    lowered = set(w.lower().strip(",.?!") for w in words)
    if lowered & NON_NAME_WORDS:
        return False
    
    if any(len(w) > 20 for w in words):
        return False
    return True


def extract_name_from_text(text):
#extract a user's name from phrases like 'my name is...', 'call me...'
    for pat in NAME_PATTERNS:
        m = re.search(pat, text, flags=re.I)
        if m:
            candidate = clean_name_candidate(m.group(1))
            candidate = re.sub(r"^it's\s+", "", candidate, flags=re.I)
            if re.search(r"\b(for|to|at|on|in|tonight)\b", candidate, flags=re.I):
                continue
            if looks_like_name(candidate):
                return " ".join([w.capitalize() for w in candidate.split()])
    return None



# DATASET LOADING

def load_space_dataset(path=DATASET_FILE):
    smalltalk_rows, qa_rows, intent_rows, menu_rows = [], [], [], []
    if not os.path.exists(path):
        print(f"Warning: dataset file {path} not found.")
        return smalltalk_rows, qa_rows, intent_rows, menu_rows

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        field_map = {name.strip().lower(): name for name in (reader.fieldnames or [])}
        cat_key = field_map.get("category")
        if not cat_key:
            print("Warning: 'category' column not found in dataset headers:", reader.fieldnames)
            return smalltalk_rows, qa_rows, intent_rows, menu_rows

        for row in reader:
            cat = (row.get(cat_key) or "").strip().lower()
            if cat == "smalltalk":
                smalltalk_rows.append(row)
            elif cat == "qa":
                qa_rows.append(row)
            elif cat == "intent":
                intent_rows.append(row)

            elif cat == "menu":
                menu_rows.append(row)

    print(
        f"Loaded {len(smalltalk_rows)} smalltalk, {len(qa_rows)} QA, "
        f"{len(intent_rows)} intent, {len(menu_rows)} menu rows from {path}."
    )

    return smalltalk_rows, qa_rows, intent_rows, menu_rows
smalltalk_rows, qa_rows, intent_rows, menu_rows = load_space_dataset()
# collect all greeting-style responses from the dataset
greeting_responses = []
for r in smalltalk_rows:
    intent_val = (r.get("intent") or "").strip().lower()
    resp = (r.get("response") or "").strip()
    if intent_val == "greeting" and resp:
        greeting_responses.append(resp)

print(f"Loaded {len(greeting_responses)} greeting responses for random replies.")

# intent model

intent_texts = []
intent_labels = []

for r in intent_rows:
    p = (r.get("prompt") or "").strip()
    lab = (r.get("intent") or "").strip()
    if p and lab:

        intent_texts.append(p)
        intent_labels.append(lab)

if intent_texts:
    print(f"Training intent model from {len(intent_texts)} intent examples in {DATASET_FILE}.")

    intent_vect = CountVectorizer(stop_words="english", ngram_range=(1, 2))
    X_counts = intent_vect.fit_transform(intent_texts)
    intent_tfidf = TfidfTransformer(sublinear_tf=True, use_idf=True)
    X_tfidf = intent_tfidf.fit_transform(X_counts)

    temp_clf = LogisticRegression(max_iter=500)
    cv_scores = cross_val_score(temp_clf, X_tfidf, intent_labels, cv=5)
    print(f"Intent 5-fold CV accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

    intent_clf = LogisticRegression(max_iter=500)
    intent_clf.fit(X_tfidf, intent_labels)
else:

    print("No intent rows found in dataset — using tiny fallback intents.")
    fallback_intents = {
        "book_table": [
            "I want to book a table", "book a table for 2",
            "reserve a space booth", "book an interstellar dining slot"
        ],
        "cancel_booking": [
            "cancel my reservation", "I want to cancel my booking", "delete my booking"
        ],
        "change_booking": [
            "change my reservation time", "move my booking", "modify my table booking"
        ],
        "greeting": ["hello", "hi", "hey"],
        "goodbye": ["bye", "good night", "see you later"],
    }
    texts, labels = [], []
    for lab, examples in fallback_intents.items():
        texts.extend(examples)
        labels.extend([lab] * len(examples))
    intent_vect = CountVectorizer(stop_words="english", ngram_range=(1, 2))
    X_counts = intent_vect.fit_transform(texts)
    intent_tfidf = TfidfTransformer(sublinear_tf=True, use_idf=True)
    X_tfidf = intent_tfidf.fit_transform(X_counts)
    intent_clf = LogisticRegression(max_iter=500)
    intent_clf.fit(X_tfidf, labels)


def predict_intent(user_input):
    """Predict the user's intent using a TF-IDF + Logistic Regression classifier."""
    X_new_counts = intent_vect.transform([user_input])
    X_new_tfidf = intent_tfidf.transform(X_new_counts)
    probs = intent_clf.predict_proba(X_new_tfidf)[0]
    pred = intent_clf.classes_[np.argmax(probs)]
    confidence = float(np.max(probs))
    return pred, confidence

# small talk retrieveal

smalltalk_prompts = []
smalltalk_responses = []
for r in smalltalk_rows:
    p = (r.get("prompt") or "").strip()
    resp = (r.get("response") or "").strip()
    if p and resp:
        smalltalk_prompts.append(p.lower())
        smalltalk_responses.append(resp)

if smalltalk_prompts:
    st_vect = CountVectorizer(stop_words="english", ngram_range=(1, 2))
    st_counts = st_vect.fit_transform(smalltalk_prompts)
    st_tfidf = TfidfTransformer(sublinear_tf=True, use_idf=True)
    st_matrix = st_tfidf.fit_transform(st_counts)
else:
    st_vect = None
    st_tfidf = None
    st_matrix = None


def smalltalk_reply(user_text, user_name=None):
    #returns the closest smalltalk response based on cosine similarity
    if not smalltalk_prompts:
        return "Hello! (smalltalk dataset empty)", 0.0
    text = user_text.lower().strip()
    q_counts = st_vect.transform([text])
    q_tfidf = st_tfidf.transform(q_counts)
    sims = cosine_similarity(q_tfidf, st_matrix)[0]
    best_idx = int(np.argmax(sims))
    score = float(sims[best_idx])
    resp = smalltalk_responses[best_idx]
    base_prompt = smalltalk_prompts[best_idx]
    if user_name and any(g in base_prompt for g in ["hello", "hi", "hey", "good morning", "good evening"]):
        return f"{resp} {user_name}!", score
    return resp, score

# qa retrieval

qa_questions = []
qa_answers = []
for r in qa_rows:
    q = (r.get("prompt") or "").strip()
    a = (r.get("response") or "").strip()
    if q and a:
        qa_questions.append(q.lower())
        qa_answers.append(a)

if qa_questions:
    qa_vect = CountVectorizer(ngram_range=(1, 2))
    qa_counts = qa_vect.fit_transform(qa_questions)
    qa_tfidf = TfidfTransformer(sublinear_tf=True, use_idf=True)
    qa_matrix = qa_tfidf.fit_transform(qa_counts)
else:
    qa_vect = None
    qa_tfidf = None
    qa_matrix = None


def qa_reply(user_text):
    #retrieve the most similar QA entry from the dataset using TF-IDF search
    if not qa_questions:
        return "Sorry, I don't have any knowledge base loaded yet.", 0.0
    text = user_text.lower().strip()
    q_counts = qa_vect.transform([text])
    q_tfidf = qa_tfidf.transform(q_counts)
    sims = cosine_similarity(q_tfidf, qa_matrix)[0]
    best_idx = int(np.argmax(sims))
    score = float(sims[best_idx])
    return qa_answers[best_idx], score


def generate_booking_confirmation_text(booking):
#Template-based NLG for booking confirmations
    name = booking.get("name") or "space traveler"
    timeslot = booking.get("timeslot", "")
    party = booking.get("party_size", "?")
    special = booking.get("special") or booking.get("special_requests")

    date_str, time_str = None, None
    if " " in timeslot:
        date_str, time_str = timeslot.split(" ", 1)
    else:
        date_str = timeslot

    openings = [

        "Booking confirmed!",
        "You're all set.",
        "Reservation successful!",
        "Interstellar table secured!"
    ]
    opening = random.choice(openings)

    if date_str and time_str:
        base = f"{opening} {name}, we have a table for {party} on {date_str} at {time_str}."
    elif date_str:
        base = f"{opening} {name}, we have a table for {party} on {date_str}."
    else:
        base = f"{opening} {name}, we have a table for {party}."

    if special:
        base += f" I've also noted your special request: {special}."

    return base

# conversation engine

class ConversationEngine:
    # booking sub-states
    ST_IDLE = "idle"
    ST_BOOK_NAME = "book_name"

    ST_BOOK_DATE = "book_date"
    ST_BOOK_TIME = "book_time"
    ST_BOOK_PARTY = "book_party"
    ST_BOOK_PHONE = "book_phone"
    ST_BOOK_SPECIAL = "book_special"
    ST_BOOK_CONFIRM = "book_confirm"
    ST_BOOK_ALT_CHOICE = "book_alt_choice"
    ST_CANCEL_LOOKUP = "cancel_lookup"
    ST_CANCEL_CHOOSE = "cancel_choose"

    ST_CHANGE_LOOKUP = "change_lookup"
    ST_CHANGE_CHOOSE = "change_choose"
    ST_CHANGE_DATE = "change_date"
    ST_CHANGE_TIME = "change_time"

    def __init__(self):
        self.session = load_session()
        self.tm = TransactionManager(bookings_file=BOOKINGS_FILE)
        self.state = self.ST_IDLE
        self.slots = {}
        self.pending = {}  # scratch space for cancel/change flows
        self.ended = False
    # session helpers 
    def get_user_name(self):
        return self.session.get("name")
    def set_user_name(self, name):
        self.session["name"] = name
        save_session(self.session)

    # greeting text 
    def _greeting_text(self):
        stored_name = self.get_user_name()
        base = random.choice(greeting_responses) if greeting_responses else "Hello space traveler!"
        if stored_name:
            return f"{base} Great to see you again, {stored_name}!"
        return f"{base} How can I assist you today?"

    def welcome_message(self):
        return ("Hello! Welcome StarDine Station, I'm your restaurant assistant for "
                "tonight! Type 'quit' to exit. Type 'help' for options.")

    # main entry point
    def step(self, user_text):
        
       # Process one user message. Returns a list of bot message strings.
       #this mirrors the branching logic of the original chatbot() loop.
        
        user = (user_text or "").strip()
        messages = []

        if not user:
            messages.append("I didn't catch that — say something or type 'help'.")
            return messages

        #if were in the middle of a multi-turn flow, route there first.
        if self.state != self.ST_IDLE:
            return self._continue_flow(user)

        if user.lower() in ["quit", "exit"]:
            self.ended = True

            messages.append("Goodbye!")
            return messages

        if user.lower() in ["help", "options"]:
            messages.append(
                "Examples: 'book a table', 'cancel my reservation', 'change my booking', "
                "'what can you do', 'what are stocks and bonds', 'tell me a space fact'."
            )
            return messages

        # Identity handling
        name = extract_name_from_text(user)
        if name:
            self.set_user_name(name)

            messages.append(f"Nice to meet you, {name}! I'll remember that.")
            return messages

        if re.search(r"\b(what\s+is\s+my\s+name|what's my name|who am I|do you know my name|whats my name)\b",
                     user, flags=re.I):
            stored = self.get_user_name()
            if stored:
                messages.append(f"You told me your name is {stored}.")
            else:
                messages.append("I don't know your name yet. You can tell me by saying 'My name is ...' or 'Call me ...'.")
            return messages

        # RULE-BASED GREETING
        if is_pure_greeting(user):
            messages.append(self._greeting_text())

            return messages

        # SMALLTALK
        if smalltalk_prompts:
            st_resp, st_score = smalltalk_reply(user, user_name=self.get_user_name())
            if st_score > 0.3:
                messages.append(st_resp)
                return messages

        # QA
        if qa_questions:
            answer, score = qa_reply(user)
            if score > 0.80:
                messages.append(answer)
                return messages

        # INTENT
        intent, conf = predict_intent(user)

        intent_keyword_patterns = {
            "book_table": r"\b(book|reserve|booking|table)\b",

            "cancel_booking": r"\b(cancel|delete|remove)\b",
            "change_booking": r"\b(change|move|modify|reschedul(e|ing)?)\b",
        }
        pattern = intent_keyword_patterns.get(intent)
        if pattern and not re.search(pattern, user, flags=re.I):
            conf = 0.0

        if conf < CONFIDENCE_THRESHOLD:
            messages.append("I'm not sure I understood. You can say 'help' to see examples.")
            return messages

        # INTENT HANDLERS
        if intent == "greeting":

            messages.append(self._greeting_text())
            return messages

        elif intent == "book_table":
            messages.append("Great — I can help with a booking.")
            messages.extend(self._start_booking(user))
            return messages

        elif intent == "cancel_booking":
            self.state = self.ST_CANCEL_LOOKUP
            messages.append("Do you have a booking ID? If not, type the name the reservation is under:")
            return messages

        elif intent == "change_booking":
            self.state = self.ST_CHANGE_LOOKUP
            messages.append("Please provide booking ID or the name on the reservation:")
            return messages

        elif intent == "goodbye":
            self.ended = True
            messages.append("Goodbye! Have a lovely day.")
            return messages

        else:
            messages.append(
                f"Detected intent '{intent}' (confidence {conf:.2f}). "
                "If this wasn't right, try rephrasing or type 'help'."
            )
            return messages

    #  booking slot-filling state machine 
    def _start_booking(self, initial_user_text):
        #begin the booking flow; mirrors collect_booking_slots() setup
        messages = []
        user_name = self.get_user_name()
        self.slots = {
            "name": user_name,
            "date": None,
            "time": None,
            "party_size": None,
            "phone": None,
            "special_requests": None,
            "timeslot": None,
        }
        ps = extract_party_size(initial_user_text)
        if ps:
            self.slots["party_size"] = ps
        ph = extract_phone(initial_user_text)
        if ph:
            self.slots["phone"] = ph

        return self._advance_booking(messages)

    def _advance_booking(self, messages):
        """
        Looks at self.slots and figures out which question to ask next,
        setting self.state accordingly. Appends the question to messages
        and returns it.
        """
        if not self.slots.get("name"):
            self.state = self.ST_BOOK_NAME
            messages.append("Under what name should I make the reservation?")
            return messages

        if not self.slots.get("date"):
            self.state = self.ST_BOOK_DATE
            messages.append("What date would you like? (DD/MM/YYYY or 'today'/'tomorrow')")
            return messages

        if not self.slots.get("time"):
            self.state = self.ST_BOOK_TIME
            messages.append("What time (e.g. 19:00 or 7pm)?")
            return messages

        if not self.slots.get("party_size"):
            self.state = self.ST_BOOK_PARTY
            messages.append("How many people is the booking for?")
            return messages

        if self.slots.get("phone") is None and not self.slots.get("_phone_asked"):
            self.state = self.ST_BOOK_PHONE
            messages.append("Would you like to provide a phone number? (optional, or type 'skip')")

            return messages

        if not self.slots.get("_special_asked"):
            self.state = self.ST_BOOK_SPECIAL
            messages.append("Any special requests? (optional, or type 'no')")
            return messages

        # All slots collected -> finalize timeslot & try to book
        if not self.slots.get("timeslot"):
            self.slots["timeslot"] = normalize_date_time(self.slots["date"], self.slots["time"])

        return self._try_create_booking(messages)

    def _try_create_booking(self, messages):
        slots = self.slots
        if not slots.get("timeslot"):
            messages.append("I couldn't parse that date/time. Let's try again later.")

            self.state = self.ST_IDLE
            return messages

        timeslot = slots["timeslot"]
        party = int(slots["party_size"])

        if self.tm.is_available(timeslot, party):
            self.state = self.ST_BOOK_CONFIRM
            messages.append(
                f"Confirm booking for {slots['name']} — {party} people on {timeslot}? (yes/no)"
            )
            return messages
        else:
            alts = self.tm.find_alternative_slots(timeslot, party)
            if alts:
                self.pending["alts"] = alts
                self.state = self.ST_BOOK_ALT_CHOICE
                lines = ["Unfortunately that slot is full. I can offer these alternatives:"]
                for alt in alts:
                    lines.append(f"  - {alt}")
                lines.append("Would you like one of these? (type exact timeslot or 'no')")
                messages.extend(lines)
                return messages
            else:
                messages.append("Sorry — no nearby alternative slots available. Try another date.")
                self.state = self.ST_IDLE
                return messages

    def _continue_flow(self, user):
        #   route to the right handler depending on self.state
        messages = []

        # Universal cancel command for any in-progress flow
        if is_cancel_command(user) and self.state not in (
            self.ST_BOOK_CONFIRM, self.ST_BOOK_ALT_CHOICE
        ):
            messages.append("Okay, I've stopped that for now.")
            self.state = self.ST_IDLE
            self.slots = {}
            self.pending = {}
            return messages

        if self.state == self.ST_BOOK_NAME:
            if is_cancel_command(user):
                messages.append("Okay, cancelling the booking process for now.")
                self.state = self.ST_IDLE
                return messages
            if user:
                self.slots["name"] = user
            return self._advance_booking(messages)

        if self.state == self.ST_BOOK_DATE:

            if is_cancel_command(user):
                messages.append("Okay, stopping the booking. You can start again any time.")
                self.state = self.ST_IDLE
                return messages
            if not user:
                messages.append("Please provide a date (e.g., 12/11/2025).")
                return messages
            if user.lower() in ["today", "tomorrow"]:

                d = datetime.now() + (timedelta(days=1) if user.lower() == "tomorrow" else timedelta(days=0))
                self.slots["date"] = d.strftime("%d/%m/%Y")
                messages.append("Great, date locked in. Let's sort the time next.")
                return self._advance_booking(messages)
            else:
                maybe = normalize_date_time(user, "00:00")
                if maybe:
                    date_str = maybe.split()[0]
                    try:

                        d = datetime.strptime(date_str, "%d/%m/%Y")
                        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
                        if d < today:
                            messages.append("That date seems to be in the past. Please choose a future date.")
                            return messages
                        else:
                            self.slots["date"] = date_str
                            messages.append("Great, date locked in. Let's sort the time next.")
                            return self._advance_booking(messages)
                    except ValueError:
                        messages.append("That didn't look like a valid date. Please try again, e.g. 12/11/2025.")
                        return messages
                    
                else:
                    messages.append("Please give a date like 12/11/2025.")
                    return messages

        if self.state == self.ST_BOOK_TIME:
            if is_cancel_command(user):

                messages.append("No problem, I've stopped the booking process.")
                self.state = self.ST_IDLE
                return messages
            if not user:
                messages.append("Please give a time like 19:00 or 7pm.")
                return messages
            maybe = normalize_date_time(self.slots["date"], user)
            if maybe:
                self.slots["time"] = user
                self.slots["timeslot"] = maybe
                messages.append("Nice, time confirmed. Just a couple more details to go...")
                return self._advance_booking(messages)
            else:
                messages.append("I couldn't parse that time. Try '19:00' or '7pm'.")
                return messages

        if self.state == self.ST_BOOK_PARTY:
            if is_cancel_command(user):
                messages.append("Okay, stopping the booking.")
                self.state = self.ST_IDLE
                return messages
            if not user.isdigit():
                messages.append("Please enter a number like 2 or 4.")
                return messages
            size = int(user)
            if size < 1:
                messages.append("The booking must be for at least 1 person.")
                return messages
            elif size > 8:
                messages.append("For groups larger than 8, please contact our crew directly. Try a smaller number.")
                return messages
            else:
                self.slots["party_size"] = size
                messages.append("Almost done – just contact details and any special requests.")
                return self._advance_booking(messages)

        if self.state == self.ST_BOOK_PHONE:
            if is_cancel_command(user):
                messages.append("Stopping the booking as requested.")
                self.state = self.ST_IDLE
                return messages
            self.slots["_phone_asked"] = True
            if user and user.lower() != "skip":
                ph = extract_phone(user)
                self.slots["phone"] = ph if ph else user
            return self._advance_booking(messages)

        if self.state == self.ST_BOOK_SPECIAL:
            if is_cancel_command(user):
                messages.append("Booking process stopped.")
                self.state = self.ST_IDLE
                return messages
            self.slots["_special_asked"] = True
            if user and user.lower() not in ["no", "none"]:

                self.slots["special_requests"] = user
            return self._advance_booking(messages)

        if self.state == self.ST_BOOK_CONFIRM:
            ans = user.strip().lower()
            self.state = self.ST_IDLE
            if ans in ["yes", "y"]:
                try:
                    booking = self.tm.create_booking(
                        name=self.slots["name"],
                        timeslot=self.slots["timeslot"],
                        party_size=int(self.slots["party_size"]),
                        phone=self.slots.get("phone"),
                        special=self.slots.get("special_requests")
                    )
                    confirmation_text = generate_booking_confirmation_text(booking)
                    messages.append(f"{confirmation_text} Your booking ID is {booking['booking_id']}.")
                except Exception as e:
                    messages.append(str(e))
            else:
                messages.append("OK, booking not created.")

            self.slots = {}
            return messages

        if self.state == self.ST_BOOK_ALT_CHOICE:
            alts = self.pending.get("alts", [])
            ans_alt = user.strip()
            self.state = self.ST_IDLE
            if ans_alt in alts:
                try:
                    booking = self.tm.create_booking(
                        name=self.slots["name"],
                        timeslot=ans_alt,
                        party_size=int(self.slots["party_size"]),
                        phone=self.slots.get("phone"),
                        special=self.slots.get("special_requests")
                    )
                    messages.append(f"Done — your booking ID is {booking['booking_id']}.")
                except Exception as e:
                    messages.append(str(e))
            else:
                messages.append("Okay — no booking made.")
            self.slots = {}
            self.pending = {}
            return messages

        #cancel flow 
        if self.state == self.ST_CANCEL_LOOKUP:
            ans = user.strip()
            if not ans:
                messages.append("No input given.")
                self.state = self.ST_IDLE
                return messages
            if ans.upper().startswith("BK-"):
                results = self.tm.get_booking(booking_id=ans.upper())
            else:

                results = self.tm.get_booking(name=ans)
            if not results:
                messages.append("No booking found. Please check booking ID or name.")
                self.state = self.ST_IDLE
                return messages
            lines = ["I found the following bookings:"]
            for r in results:
                lines.append(
                    f"  - {r['booking_id']}: {r['name']} on {r['timeslot']} "
                    f"for {r['party_size']} (status {r.get('status')})"

                )
            lines.append("Enter booking ID to cancel (or 'none'):")
            messages.extend(lines)
            self.state = self.ST_CANCEL_CHOOSE
            return messages

        if self.state == self.ST_CANCEL_CHOOSE:
            bid = user.strip()
            self.state = self.ST_IDLE
            if bid and bid in self.tm.bookings:
                ok = self.tm.cancel_booking(bid)
                if ok:
                    messages.append(f"Booking {bid} cancelled.")
                else:
                    messages.append("Could not cancel (maybe already cancelled).")
            else:
                messages.append("No cancellation performed.")
            return messages

        # change flow
        if self.state == self.ST_CHANGE_LOOKUP:
            ans = user.strip()
            if not ans:
                messages.append("No input provided.")
                self.state = self.ST_IDLE
                return messages
            if ans.upper().startswith("BK-"):

                results = self.tm.get_booking(booking_id=ans.upper())
            else:
                results = self.tm.get_booking(name=ans)
            if not results:
                messages.append("No booking found.")
                self.state = self.ST_IDLE
                return messages

            if len(results) > 1:
                lines = ["Multiple bookings found:"]

                for r in results:
                    lines.append(f"  - {r['booking_id']}: {r['name']} on {r['timeslot']} for {r['party_size']}")
                lines.append("Enter booking ID to change:")
                messages.extend(lines)
                self.state = self.ST_CHANGE_CHOOSE
                return messages
            else:
                bid = results[0]["booking_id"]
                if bid not in self.tm.bookings:
                    messages.append("Booking ID not found.")
                    self.state = self.ST_IDLE
                    return messages
                
                self.pending["bid"] = bid
                self.state = self.ST_CHANGE_DATE
                messages.append("New date (DD/MM/YYYY or 'today'/'tomorrow'):")
                return messages

        if self.state == self.ST_CHANGE_CHOOSE:
            bid = user.strip()
            if bid not in self.tm.bookings:
                messages.append("Booking ID not found.")
                self.state = self.ST_IDLE
                return messages
            self.pending["bid"] = bid
            self.state = self.ST_CHANGE_DATE
            messages.append("New date (DD/MM/YYYY or 'today'/'tomorrow'):")
            return messages

        if self.state == self.ST_CHANGE_DATE:

            self.pending["new_date"] = user.strip()
            self.state = self.ST_CHANGE_TIME
            messages.append("New time (e.g. 19:00 or 7pm):")
            return messages

        if self.state == self.ST_CHANGE_TIME:
            new_date = self.pending.get("new_date")
            new_time = user.strip()
            new_slot = normalize_date_time(new_date, new_time)
            self.state = self.ST_IDLE
            if not new_slot:
                messages.append("Couldn't parse the new date/time.")
                self.pending = {}
                return messages
            bid = self.pending.get("bid")
            try:
                updated = self.tm.change_booking_time(bid, new_slot)
                messages.append(f"Booking {bid} moved to {updated['timeslot']}.")
            except Exception as e:
                messages.append(str(e))
            self.pending = {}
            return messages

        #fallback 
        self.state = self.ST_IDLE
        messages.append("Let's start over — how can I help?")
        return messages