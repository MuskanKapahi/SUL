import re

def main():
    try:
        with open('Project_Report.md', 'r', encoding='utf-8') as f:
            text = f.read()

        def bold_heading(match):
            hashes = match.group(1)
            content = match.group(2).strip()
            
            # Prevent double bolding
            if content.startswith('**') and content.endswith('**'):
                return f"{hashes} {content}"
                
            return f"{hashes} **{content}**"

        # Targets # up to #### headings
        new_text = re.sub(r'^(#{1,4})\s+(.*?)$', bold_heading, text, flags=re.MULTILINE)

        with open('Project_Report.md', 'w', encoding='utf-8') as f:
            f.write(new_text)

        print("All headings have been permanently bolded.")
    
    except Exception as e:
        print("Error:", e)

if __name__ == "__main__":
    main()
