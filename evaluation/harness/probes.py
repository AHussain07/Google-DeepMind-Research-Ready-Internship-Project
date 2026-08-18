"""A small fixed set of in-scope CO1101 questions used to drive latency and
smoke tests before the full benchmark (Task 2) exists. Hand-written against the
corpus topics so they retrieve and generate real (non-refusal) answers, which
is the slower and more representative path to time."""

LATENCY_PROBES = [
    "How is a computer defined?",
    "What is Moore's Law?",
    "What is a network protocol?",
    "What is the Internet?",
    "What is the difference between analog and digital computers?",
    "What is an operating system?",
    "How does binary represent numbers?",
    "What is the purpose of an IP address?",
    "What are the main components of a computer system?",
    "What is the difference between hardware and software?",
    "What does a shell do in Unix?",
    "How do you list files in a Unix directory?",
    "What is the fetch-execute cycle?",
    "What is the role of the CPU?",
    "What is a URL made up of?",
]
