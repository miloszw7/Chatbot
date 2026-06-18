import os
import json
import re
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
#constant
BOOKINGS_FILE = "bookings.json"

DEFAULT_CAPACITY = 30  # total seats available per timeslot
TIMESLOT_FORMAT = "%d/%m/%Y %H:%M"  # canonical storage format

# Utilities for parsing dates/times/party sizes/phones
# Matches DD/MM/YYYY or DD-MM-YYYY etc.
date_regex = re.compile(r"\b([0-3]?\d)[/.\-]([0-1]?\d)[/.\-](\d{2,4})\b")

# Matches HH:MM
time_regex = re.compile(r"\b([0-2]?\d)[:.]([0-5]\d)\b")

# Matches "for 2", "party of 4", "3 people", "2 persons"
party_regex = re.compile(

    r"\bfor (\d{1,2})\b|\bparty of (\d{1,2})\b|\b(\d{1,2}) people\b|\b(\d{1,2}) persons\b",
    re.I
)

# Matches phone numbers of realistic length
phone_regex = re.compile(r"(\+?\d[\d \-]{6,}\d)")


def normalize_date_time(date_str: Optional[str], time_str: Optional[str]) -> Optional[str]:

    try:
        if date_str is None or time_str is None:
            return None

        #  Normalize date 
        m = date_regex.search(date_str)

        if not m:
            return None
        d, mth, yr = m.groups()
        

        # Normalize 2-digit years (simple heuristic: 20xx)
        if len(yr) == 2:
            yr = "20" + yr

        date_part = f"{int(d):02d}/{int(mth):02d}/{int(yr)}"
        #normalize time 
        mt = time_regex.search(time_str)
        if not mt:
            # Attempt am/pm parsing

            ampm = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)", time_str, re.I)
            if ampm:
                hour = int(ampm.group(1))
                minute = int(ampm.group(2) or 0)

                # 12-hour clock conversion
                if ampm.group(3).lower() == "pm" and hour != 12:
                    hour += 12
                if ampm.group(3).lower() == "am" and hour == 12:
                    hour = 0

                time_part = f"{hour:02d}:{minute:02d}"
            else:

                return None
        else:
            hour, minute = mt.groups()
            time_part = f"{int(hour):02d}:{int(minute):02d}"

        # Construct datetime
        dt = datetime.strptime(f"{date_part} {time_part}", TIMESLOT_FORMAT)
        return dt.strftime(TIMESLOT_FORMAT)

    except Exception:
        return None


def extract_party_size(text: str) -> Optional[int]:
    m = party_regex.search(text)
    if not m:
        return None
    for g in m.groups():
        if g:
            return int(g)
    return None


def extract_phone(text: str) -> Optional[str]:
    m = phone_regex.search(text)
    if m:
        return re.sub(r"[^\d+]", "", m.group(1))
    return None

# TRANSACTION MANAGER
#stores, retrieves and manipulates booking records

class TransactionManager:
 

    def __init__(self, bookings_file: str = BOOKINGS_FILE, capacity: int = DEFAULT_CAPACITY):
        self.bookings_file = bookings_file
        self.capacity = capacity
        self.bookings = {}  # Maps booking_id -> booking dict
        self._load()

    def _load(self):

        """Load bookings from disk into memory."""
        if os.path.exists(self.bookings_file):
            try:
                with open(self.bookings_file, "r", encoding="utf8") as f:
                    self.bookings = json.load(f)
            except Exception:
                self.bookings = {}
        else:
            self.bookings = {}

    def _save(self):
        """Write current booking data to disk."""
        with open(self.bookings_file, "w", encoding="utf8") as f:
            json.dump(self.bookings, f, indent=2, ensure_ascii=False)

    #Booking utilities

    def _generate_booking_id(self) -> str:

        # Extract numeric components
        existing = [
            int(bid.split("-")[-1])
            for bid in self.bookings.keys()
            if bid.startswith("BK-")

        ]
        nxt = max(existing) + 1 if existing else 1
        return f"BK-{nxt:04d}"

    def seats_booked_for_slot(self, slot: str) -> int:
        
      #  Count how many seats are already booked in a given timeslot,
     #   considering only active bookings
        
        total = 0
        for b in self.bookings.values():
            if b.get("timeslot") == slot and b.get("status", "active") == "active":
                total += int(b.get("party_size", 0))
        return total

    def is_available(self, slot: str, party_size: int) -> bool:
        
       #check whether a slot has enough remaining capacity
       # for the requested party size.
        
        return (self.seats_booked_for_slot(slot) + party_size) <= self.capacity

    def find_alternative_slots(
        self,
        slot: str,
        party_size: int,

        deltas_minutes=[-60, -30, 30, 60]
    ) -> List[str]:
      
        dt = datetime.strptime(slot, TIMESLOT_FORMAT)
        alternatives = []

        for d in deltas_minutes:
            cand = dt + timedelta(minutes=d)
            cand_slot = cand.strftime(TIMESLOT_FORMAT)


            if self.is_available(cand_slot, party_size):
                alternatives.append(cand_slot)

        return alternatives


    def create_booking(
        self,
        name: str,
        timeslot: str,
        party_size: int,
        phone: Optional[str] = None,
        special: Optional[str] = None
    ) -> Dict[str, Any]:
        
     #   create a new booking and store it in the system
        if not self.is_available(timeslot, party_size):
            raise ValueError("Timeslot not available")

        booking_id = self._generate_booking_id()
        booking = {
            "booking_id": booking_id,
            "name": name,
            "timeslot": timeslot,

            "party_size": int(party_size),
            "phone": phone,
            "special_requests": special,
            "status": "active",
            "created_at": datetime.utcnow().isoformat(),
        }

        self.bookings[booking_id] = booking
        self._save()
        return booking

    def get_booking(self, booking_id: str = None, name: str = None) -> List[Dict[str, Any]]:
        
      #  Retrieve bookings 
       # Returns a list of matching bookings 
        
        results = []
        for b in self.bookings.values():
            if booking_id and b.get("booking_id") == booking_id:
                results.append(b)

            elif name and b.get("name", "").lower() == name.lower():
                results.append(b)
        return results

    def cancel_booking(self, booking_id: str) -> bool:

        if (
            booking_id in self.bookings
            and self.bookings[booking_id].get("status") == "active"
        ):
            self.bookings[booking_id]["status"] = "cancelled"

            self.bookings[booking_id]["cancelled_at"] = datetime.utcnow().isoformat()
            self._save()
            return True
        return False

    def change_booking_time(self, booking_id: str, new_timeslot: str) -> Dict[str, Any]:
    
        if booking_id not in self.bookings:
            raise KeyError("Booking not found")

        b = self.bookings[booking_id]
        party_size = b.get("party_size", 1)

        if not self.is_available(new_timeslot, party_size):
            raise ValueError("Requested new timeslot unavailable")

        b["timeslot"] = new_timeslot
        b["modified_at"] = datetime.utcnow().isoformat()
        self._save()
        return b