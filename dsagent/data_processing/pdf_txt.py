import fitz

def extract_selective_pages_fitz(pdf_path, txt_path, pages_to_convert):
    """
    Extract specific pages using PyMuPDF
    
    Args:
        pages_to_convert: List of page numbers (1-indexed or 0-indexed)
                         Can be list, range, or single number
    """
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    text = ""
    
    # Convert to 0-indexed if needed and validate
    pages = []
    for page_num in pages_to_convert:
        if isinstance(page_num, int):
            # If number is > total_pages, assume 1-indexed and convert to 0-indexed
            if page_num > total_pages:
                page_idx = page_num - 1
            else:
                page_idx = page_num
            
            if 0 <= page_idx < total_pages:
                pages.append(page_idx)
            else:
                print(f"Warning: Page {page_num} is out of range (1-{total_pages})")
    
    print(f"Converting pages: {[p+1 for p in pages]}")
    
    for page_idx in pages:
        page = doc[page_idx]
        page_text = page.get_text("text")
        text += f"\n=== Page {page_idx + 1} ===\n"
        text += page_text + "\n"
    
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(text)
    
    doc.close()
    print(f"Successfully extracted {len(pages)} pages to {txt_path}")
    return text

# Usage examples
#extract_selective_pages_fitz("./raw_data/ThisiswhatBIshoulddo.pdf", "output.txt", [1, 3, 5])           # Pages 1, 3, 5
extract_selective_pages_fitz("../raw_data/机器学习_周志华.pdf", "output_ml_zzh.txt", range(1, 442))        # Pages 5-10
#extract_selective_pages_fitz("book.pdf", "output.txt", [10, 15, 20, 25])    # Specific pages