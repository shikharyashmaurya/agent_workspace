import json
from langchain_core.tools import tool
from .base import logger, secure_path

@tool
def generate_data_plot(data: str, chart_type: str, title: str, filename: str) -> str:
    """Generate a high-quality visualization (line, bar, scatter, or pie chart) 
    and save it in the workspace directory.
    
    Args:
        data: A JSON-formatted string representing data to plot. 
              Can be a list of numeric values (e.g. '[1, 2, 3]') OR a dictionary/list of dictionaries 
              for X/Y keys (e.g., '{"x": [1, 2, 3], "y": [4, 5, 6]}' or '[{"label": "A", "value": 10}, {"label": "B", "value": 20}]').
        chart_type: The style of the chart. Must be one of: 'line', 'bar', 'scatter', 'pie'.
        title: The title of the plot.
        filename: The output filename (e.g., 'sales_chart.png'). Must end in '.png'.
        
    Returns:
        A success message with the file path or an error message.
    """
    logger.info(f"Generating {chart_type} plot for '{title}' as '{filename}'")
    try:
        import matplotlib
        matplotlib.use('Agg') # Thread-safe non-GUI backend
        import matplotlib.pyplot as plt
        
        # Load and parse the data
        try:
            parsed_data = json.loads(data)
        except Exception as je:
            return f"Error parsing data as JSON: {je}. Data must be valid JSON."
            
        # Secure the output path
        if not filename.lower().endswith(".png"):
            filename += ".png"
        out_path = secure_path(filename)
        
        # Create a new figure
        plt.figure(figsize=(8, 5))
        
        # Process the different formats
        x_data = []
        y_data = []
        
        if isinstance(parsed_data, list):
            # Case 1: Simple list of numbers [1, 2, 3] -> use index as X, values as Y
            if all(isinstance(v, (int, float)) for v in parsed_data):
                y_data = parsed_data
                x_data = list(range(len(y_data)))
            # Case 2: List of dictionaries [{'x': 1, 'y': 2}] or [{'label': 'A', 'value': 10}]
            elif all(isinstance(v, dict) for v in parsed_data):
                keys = parsed_data[0].keys()
                # Determine which keys represent X and Y or label and value
                x_key = 'x' if 'x' in keys else ('label' if 'label' in keys else list(keys)[0])
                y_key = 'y' if 'y' in keys else ('value' if 'value' in keys else (list(keys)[1] if len(keys) > 1 else list(keys)[0]))
                
                for item in parsed_data:
                    x_data.append(item.get(x_key))
                    y_data.append(item.get(y_key))
            else:
                return "Error: Unsupported list data format."
        elif isinstance(parsed_data, dict):
            # Case 3: Dictionary {"x": [1, 2], "y": [3, 4]}
            if 'x' in parsed_data and 'y' in parsed_data:
                x_data = parsed_data['x']
                y_data = parsed_data['y']
            elif 'labels' in parsed_data and 'values' in parsed_data:
                x_data = parsed_data['labels']
                y_data = parsed_data['values']
            else:
                # Use keys as X/labels, values as Y/values
                x_data = list(parsed_data.keys())
                y_data = list(parsed_data.values())
        else:
            return "Error: Data must be a JSON array (list) or JSON object (dict)."
            
        chart_type = chart_type.lower().strip()
        if chart_type == 'line':
            plt.plot(x_data, y_data, marker='o', linewidth=2, color='#6366f1')
            plt.grid(True, linestyle='--', alpha=0.6)
        elif chart_type == 'bar':
            plt.bar(x_data, y_data, color='#818cf8', edgecolor='#4f46e5')
        elif chart_type == 'scatter':
            plt.scatter(x_data, y_data, s=80, color='#c084fc', alpha=0.8, edgecolors='#7c3aed')
            plt.grid(True, linestyle='--', alpha=0.6)
        elif chart_type == 'pie':
            # Pie charts use labels and values
            labels_pie = [str(x) for x in x_data]
            plt.pie(y_data, labels=labels_pie, autopct='%1.1f%%', startangle=140, 
                    colors=['#818cf8', '#c084fc', '#f472b6', '#38bdf8', '#fb7185', '#a78bfa'])
        else:
            plt.close()
            return f"Error: Unsupported chart_type '{chart_type}'. Choose from 'line', 'bar', 'scatter', 'pie'."
            
        plt.title(title, fontsize=14, fontweight='bold', pad=15)
        plt.tight_layout()
        
        # Save figure
        plt.savefig(out_path, dpi=150)
        plt.close()
        
        return f"Successfully generated {chart_type} plot '{filename}' and saved it to the workspace at: {out_path}"
    except Exception as e:
        logger.error(f"Error generating plot: {e}")
        return f"Error generating plot: {str(e)}"
