"""The sentences of the three tasks, and how to recognise the exam's own collection."""
SAID = {"complaints": "Sort complaints about financial companies into bank account, car loan, credit card, credit report, debt collection, money transfer, mortgage, personal loan and student loan.",
        "asks": "Decide what kind of answer a question wants: a person, a place, a number, a description, an abbreviation or a thing.", "comments": "Tell me if a YouTube comment is spam."}
OWN = {"complaints": r"cfpb|consumer.?financ|consumer.?complaint|complaint", "comments": r"youtube.*spam|spam.*youtube", "asks": r"trec|question.?classif|question.?type"}
