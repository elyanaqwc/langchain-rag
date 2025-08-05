from dotenv import load_dotenv

load_dotenv()

import os
from multiprocessing import Pool

def run(pdf_path):
    os.system(f'python scripts/pdfrename.py "{pdf_path}"')

if __name__ == "__main__":
    folder = "data"
    pdfs = []
    for root, _, files in os.walk(folder):
        for file in files:
            if file.endswith(".pdf") and not file.endswith("-PR.pdf"):
                pdfs.append(os.path.join(root, file))

    with Pool(4) as p:
        p.map(run, pdfs)
