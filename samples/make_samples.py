"""Regenerate the sample PDF: python samples/make_samples.py"""
from pathlib import Path

from fpdf import FPDF

PAGES = [
    ("Decorators",
     "A decorator is a function that takes another function and returns a new function, "
     "adding behaviour without changing the original source code. The @name syntax above a "
     "function definition is shorthand for reassigning the function to name(function).\n\n"
     "Example:\n\ndef log_calls(func):\n    @functools.wraps(func)\n    def wrapper(*args, **kwargs):\n"
     "        print('calling', func.__name__)\n        return func(*args, **kwargs)\n    return wrapper\n\n"
     "@log_calls\ndef add(a, b):\n    return a + b\n\n"
     "functools.wraps keeps the name and docstring of the original function. Common uses are "
     "logging, caching, timing and access control."),
    ("Generators",
     "A generator is a function that uses the yield keyword. Calling it returns an iterator, and "
     "each value is produced only when requested. The function pauses at each yield and resumes "
     "where it stopped. Generators use little memory because they never hold the full sequence, "
     "which makes them suitable for reading large files line by line.\n\n"
     "Generator expressions use parentheses, as in (x * x for x in range(10))."),
    ("The GIL and concurrency",
     "The Global Interpreter Lock (GIL) in CPython allows only one thread to execute Python "
     "bytecode at a time. Threads still help with I/O-bound work, because the lock is released "
     "while waiting for input or output. For CPU-bound work, use the multiprocessing module, "
     "where every process has its own interpreter and its own lock."),
    ("Lists, tuples and copying",
     "Lists are mutable and tuples are immutable. A tuple of hashable items can be a dictionary "
     "key, while a list cannot.\n\nA shallow copy (copy.copy) duplicates the outer container but "
     "shares the nested objects. A deep copy (copy.deepcopy) recursively duplicates the nested "
     "objects too, so changes to them do not affect the original."),
]

pdf = FPDF()
for title, body in PAGES:
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, body)
pdf.output(str(Path(__file__).with_name("python_interview_prep.pdf")))
