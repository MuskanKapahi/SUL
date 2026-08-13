import json
import base64

with open('data_processing_final.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

img_count = 1
for cell in nb.get('cells', []):
    if cell.get('cell_type') == 'code':
        for output in cell.get('outputs', []):
            if output.get('output_type') == 'display_data':
                data = output.get('data', {})
                if 'image/png' in data:
                    # Clean multiple chunks if any 
                    png_str = data['image/png']
                    if isinstance(png_str, list):
                        png_str = "".join(png_str)
                        
                    img_data = base64.b64decode(png_str)
                    with open(f'plot_{img_count}.png', 'wb') as img_f:
                        img_f.write(img_data)
                    print(f"Extracted plot_{img_count}.png")
                    img_count += 1
print(f"Successfully extracted {img_count - 1} images from Notebook.")
