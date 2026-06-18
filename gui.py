import tkinter as tk
from tkinter import font as tkfont
import threading
import random
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chatbot import ConversationEngine
#Palette 
BG          = "#0b0d1a"   
PANEL       = "#12152a"   
BOT_BG      = "#161c35"   
USER_BG     = "#1f3050"  
ACCENT      = "#f0b429"  
TEAL        = "#5be3c7"   
WHITE       = "#e8eaf0"  
MUTED       = "#5a6080"   
STAR_COL    = "#ffffff"
INPUT_BG    = "#0f1224"
SEND_BG     = "#f0b429"
SEND_FG     = "#0b0d1a"
SCROLLBAR   = "#1e2340"

#Constants 
STAR_COUNT  = 100
STAR_TWINK_MS = 80    

class StarCanvas(tk.Canvas):
    #animated starfield header strip

    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)
        self._stars = []
        self._ids   = []
        self.bind("<Configure>", self._on_resize)
        self._running = True
        self._tick()


    def _on_resize(self, event):
        self._build(event.width, event.height)

    def _build(self, w, h):
        self.delete("star")
        self._stars.clear()
        self._ids.clear()

        for _ in range(STAR_COUNT):
            x  = random.uniform(0, w)
            y  = random.uniform(0, h)
            r  = random.choice([0.8, 0.8, 1.0, 1.0, 1.4, 1.8])
            br = random.uniform(0.4, 1.0)
            ph = random.uniform(0, math.tau)
            sp = random.uniform(0.015, 0.06)
            oid = self.create_oval(x-r, y-r, x+r, y+r,
                                   fill=STAR_COL, outline="", tags="star")
            self._stars.append({"id": oid, "x": x, "y": y, "r": r,
                                 "br": br, "ph": ph, "sp": sp})

    def _tick(self):
        if not self._running:
            return
        try:
            for s in self._stars:
                s["ph"] += s["sp"]
                brightness = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(s["ph"]))
                v = int(255 * brightness)
                colour = f"#{v:02x}{v:02x}{v:02x}"
                self.itemconfig(s["id"], fill=colour)
        except tk.TclError:
            return
        
        self.after(STAR_TWINK_MS, self._tick)

    def destroy(self):

        self._running = False
        super().destroy()


def _hex_to_rgb(h):

    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def _blend(col_a, col_b, t):

    a, b = _hex_to_rgb(col_a), _hex_to_rgb(col_b)
    r = tuple(int(a[i] + (b[i]-a[i])*t) for i in range(3))

    return f"#{r[0]:02x}{r[1]:02x}{r[2]:02x}"
class ChatApp(tk.Tk):

    def __init__(self):

        super().__init__()
        self.title("StarDine Station")
        self.geometry("720x820")
        self.minsize(560, 600)
        self.configure(bg=BG)

        self._engine = None          # loaded in background thread
        self._ready  = False
        self._setup_fonts()
        self._build_ui()
        self._load_engine_async()

    #Fonts
    def _setup_fonts(self):
        self.f_title   = tkfont.Font(family="Georgia",      size=17, weight="bold")
        self.f_sub     = tkfont.Font(family="Georgia",      size=9,  slant="italic")
        self.f_msg     = tkfont.Font(family="Helvetica",    size=11)
        self.f_sender  = tkfont.Font(family="Helvetica",    size=9,  weight="bold")
        self.f_input   = tkfont.Font(family="Helvetica",    size=12)
        self.f_hint    = tkfont.Font(family="Helvetica",    size=9,  slant="italic")

    #UI construction
    def _build_ui(self):
        #header 
        self._header = StarCanvas(self, bg=BG, height=105, highlightthickness=0)
        self._header.pack(fill="x")
        # thin teal separator
        tk.Frame(self, bg=TEAL, height=1).pack(fill="x")

        #chat area 
        outer = tk.Frame(self, bg=BG)
        outer.pack(fill="both", expand=True, padx=0, pady=0)

        self._canvas = tk.Canvas(outer, bg=BG, highlightthickness=0,
                                  bd=0, yscrollincrement=1)
        self._scrollbar = tk.Scrollbar(outer, orient="vertical",
                                       
                                        command=self._canvas.yview,
                                        bg=SCROLLBAR, troughcolor=BG,
                                        activebackground=TEAL, width=8)
        self._canvas.configure(yscrollcommand=self._scrollbar.set)
        self._scrollbar.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)

        self._chat_frame = tk.Frame(self._canvas, bg=BG)
        self._chat_window = self._canvas.create_window(
            (0, 0), window=self._chat_frame, anchor="nw"
        )

        self._chat_frame.bind("<Configure>", self._on_frame_configure)
        self._canvas.bind("<Configure>", self._on_canvas_configure)
        self._canvas.bind_all("<MouseWheel>",  self._on_mousewheel)
        self._canvas.bind_all("<Button-4>",    self._on_mousewheel)

        self._canvas.bind_all("<Button-5>",    self._on_mousewheel)

        #thin separator above input
        tk.Frame(self, bg=TEAL, height=1).pack(fill="x")

        #input bar
        bar = tk.Frame(self, bg=PANEL, pady=10)
        bar.pack(fill="x", padx=0)

        bar.columnconfigure(0, weight=1)
        bar.columnconfigure(1, weight=0)

        self._input_var = tk.StringVar()
        self._entry = tk.Entry(bar, textvariable=self._input_var,
                                font=self.f_input, bg=INPUT_BG, fg=WHITE,
                                insertbackground=TEAL, relief="flat",
                                bd=0, highlightthickness=1,
                                highlightbackground=MUTED,
                                highlightcolor=TEAL)
        self._entry.grid(row=0, column=0, sticky="ew", padx=(14, 8), ipady=8)
        self._entry.bind("<Return>", self._on_send)

        self._send_btn = tk.Button(bar, text="Send",
                                    font=self.f_sender,
                                    bg=SEND_BG, fg=SEND_FG,
                                    activebackground=ACCENT,
                                    activeforeground=SEND_FG,
                                    relief="flat", bd=0,
                                    padx=16, pady=8,
                                    cursor="hand2",
                                    command=self._on_send)
        self._send_btn.grid(row=0, column=1, padx=(0, 14))

        # hint
        tk.Label(bar, text="type 'help' for options · 'quit' to exit",
                 font=self.f_hint, bg=PANEL, fg=MUTED).grid(
            row=1, column=0, columnspan=2, pady=(2, 0))

        self._entry.focus_set()

    

    #scroll helpers
    def _on_frame_configure(self, event):
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self._canvas.itemconfig(self._chat_window, width=event.width)

    def _on_mousewheel(self, event):
        if event.num == 4:
            self._canvas.yview_scroll(-1, "units")
        elif event.num == 5:
            self._canvas.yview_scroll(1, "units")
        else:
            self._canvas.yview_scroll(int(-event.delta / 60), "units")

    def _scroll_to_bottom(self):
        self._canvas.update_idletasks()
        self._canvas.yview_moveto(1.0)

    #Message bubbles
    def _add_message(self, text, role):
       
        is_user   = role == "user"
        is_system = role == "system"

        row = tk.Frame(self._chat_frame, bg=BG)
        row.pack(fill="x", padx=10, pady=(4, 0))

        # inner bubble wrapper
        bubble_outer = tk.Frame(row, bg=BG)

        if is_user:
            bubble_outer.pack(anchor="e", padx=(80, 4))

            bubble_col = USER_BG
            text_col   = WHITE
            sender     = "You"
            sender_col = MUTED
        elif is_system:
            bubble_outer.pack(anchor="center", padx=20)
            bubble_col = PANEL
            text_col   = MUTED
            sender     = ""
            sender_col = MUTED

        else:
            bubble_outer.pack(anchor="w", padx=(4, 80))
            bubble_col = BOT_BG
            # gold for confirmations, white otherwise
            if any(kw in text.lower() for kw in
                   ["confirmed", "booking id", "cancelled", "moved to", "reserved"]):
                text_col = ACCENT
            else:
                text_col = WHITE
            sender     = "StarDine"
            sender_col = TEAL

        # sender label
        if sender:
            tk.Label(bubble_outer, text=sender, font=self.f_sender,
                     bg=BG, fg=sender_col).pack(anchor="w" if not is_user else "e",
                                                 padx=6, pady=(2, 0))

        # bubble frame with border effect
        border_col = TEAL if not is_user else USER_BG
        border = tk.Frame(bubble_outer, bg=border_col, padx=1, pady=1)
        border.pack()

        inner = tk.Frame(border, bg=bubble_col, padx=12, pady=8)
        inner.pack()

        tk.Label(inner, text=text, font=self.f_msg,
                 bg=bubble_col, fg=text_col,
                 wraplength=420, justify="left",
                 anchor="w").pack(anchor="w")

        self._scroll_to_bottom()

    def _add_typing_indicator(self):
        frame = tk.Frame(self._chat_frame, bg=BG)
        frame.pack(fill="x", padx=10, pady=(4, 0), anchor="w")

        outer = tk.Frame(frame, bg=BG)
        outer.pack(anchor="w", padx=(4, 80))

        tk.Label(outer, text=" StarDine", font=self.f_sender,
                 bg=BG, fg=TEAL).pack(anchor="w", padx=6, pady=(2, 0))

        border = tk.Frame(outer, bg=TEAL, padx=1, pady=1)
        border.pack()
        inner = tk.Frame(border, bg=BOT_BG, padx=12, pady=8)
        inner.pack()

        dot_var = tk.StringVar(value="●  ○  ○")
        lbl = tk.Label(inner, textvariable=dot_var, font=self.f_msg,
                       bg=BOT_BG, fg=MUTED)
        lbl.pack()

        states = ["●  ○  ○", "○  ●  ○", "○  ○  ●"]
        counter = [0]
        running = [True]

        def animate():
            if running[0]:
                dot_var.set(states[counter[0] % 3])
                counter[0] += 1
                frame.after(300, animate)

        animate()
        self._scroll_to_bottom()
        return frame, running

    #loading engine 
    def _load_engine_async(self):
        self._add_message("Loading StarDine AI — one moment…", "system")
        self._entry.config(state="disabled")

        self._send_btn.config(state="disabled")

        typing_frame, running = self._add_typing_indicator()

        def _load():
            engine = ConversationEngine()
            welcome = engine.welcome_message()
            self.after(0, lambda: self._on_engine_ready(engine, welcome,
                                                         typing_frame, running))

        threading.Thread(target=_load, daemon=True).start()

    def _on_engine_ready(self, engine, welcome, typing_frame, running):
        running[0] = False
        typing_frame.destroy()
        self._engine = engine
        self._ready  = True
        self._add_message(welcome, "bot")

        self._entry.config(state="normal")
        self._send_btn.config(state="normal")
        self._entry.focus_set()

    #Send message 
    def _on_send(self, event=None):
        if not self._ready:
            return
        text = self._input_var.get().strip()
        if not text:
            return

        self._add_message(text, "user")
        self._input_var.set("")
        self._entry.config(state="disabled")
        self._send_btn.config(state="disabled")

        typing_frame, running = self._add_typing_indicator()

        def _process():
            responses = self._engine.step(text)
            ended = self._engine.ended
            self.after(0, lambda: self._deliver_responses(
                responses, ended, typing_frame, running))

        threading.Thread(target=_process, daemon=True).start()

    def _deliver_responses(self, responses, ended, typing_frame, running):
        running[0] = False
        typing_frame.destroy()

        for msg in responses:
            self._add_message(msg, "bot")

        if ended:
            self._entry.config(state="disabled")
            self._send_btn.config(state="disabled",
                                   text="Disconnected",
                                   bg=MUTED)
            self._add_message("Session ended. Restart the app to chat again.", "system")
        else:
            self._entry.config(state="normal")
            self._send_btn.config(state="normal")
            self._entry.focus_set()

if __name__ == "__main__":
    app = ChatApp()
    app.mainloop()