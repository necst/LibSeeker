from json import load
from pathlib import Path

import sys
import matplotlib.pyplot as plt


# 3. Helper function to create and save a plot
def create_metric_plot(x_data, y_data, title, y_label, filename):
    """Creates, styles, and saves a single metric plot."""
    plt.figure(figsize=(10, 6))  # Create a new figure for each plot
    plt.plot(x_data, y_data, marker='o', linestyle='-', label=y_label)

    # Set titles and labels
    plt.title(title, fontsize=16)
    plt.xlabel('CU size', fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    
    # Set y-axis limit from 0 to 1.1 for better visualization
    plt.ylim(0, 1.1)
    plt.xticks(x_data)  # Ensure all x_data points are shown
    plt.xlim(0, max(x_data)+1)  # Set x-axis limits based on CU sizes

    # Add grid and legend
    plt.grid(True)
    plt.legend()
    
    # Save the plot to a file
    plt.savefig('/tmp/'+filename)
    print(f"Plot saved as {filename}")


def create_metrics_plot_row(x_data, all_y_data, all_y_labels, main_title, filename):
    """
    Creates, styles, and saves a single image with four plots in a row (1x4 grid).
    
    Args:
        x_data (list or array): The data for the x-axis (e.g., CU sizes).
        all_y_data (list of lists): A list containing the four y-data lists 
                                  (e.g., [precision_data, recall_data, f1_data, accuracy_data]).
        all_y_labels (list of str): A list of the four y-axis labels 
                                  (e.g., ['Precision', 'Recall', 'F1-Score', 'Accuracy']).
        main_title (str): The main title for the entire figure.
        filename (str): The name of the file to save the plot.
    """
    
    num_plots = 4
    if len(all_y_data) != num_plots or len(all_y_labels) != num_plots:
        print(f"Error: This function requires exactly {num_plots} data sets and labels.")
        return

    # Create one figure and a set of 4 subplots (axes) in 1 row, 4 columns
    # Adjust figsize to be wide: (width, height)
    fig, axes = plt.subplots(nrows=1, ncols=num_plots, figsize=(24, 6))
    
    # Set a single main title for the entire figure
    fig.suptitle(main_title, fontsize=18, fontweight='bold')

    # Loop through each subplot (axis) and the corresponding data
    for ax, y_data, y_label in zip(axes, all_y_data, all_y_labels):
        # Plot the data on the specific axis 'ax'
        ax.plot(x_data, y_data, marker='o', linestyle='-')

        # Set title and labels for THIS subplot
        ax.set_title(y_label, fontsize=16) # Use the metric name as the subplot title
        ax.set_xlabel('CU size', fontsize=12)
        ax.set_ylabel(y_label, fontsize=12)
        
        # Set y-axis limit from 0 to 1.1
        ax.set_ylim(0, 1.1)
        ax.set_xticks(x_data)  # Ensure all x_data points are shown
        ax.set_xlim(0, max(x_data)+1)  # Set x-axis limits
        
        # Add grid
        ax.grid(True)
    
    # Adjust layout to prevent titles/labels from overlapping
    # The 'rect' argument makes space for the fig.suptitle
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save the entire figure to a single file
    plt.savefig('/tmp/' + filename)
    print(f"Plot saved as {filename}")
    
    # Close the figure to free up memory
    plt.close(fig)


def create_combined_metric_plot(x_data, all_y_data, all_y_labels, title, y_label, filename):
    """
    Creates, styles, and saves a single plot with multiple lines.
    
    Args:
        x_data (list or array): The data for the x-axis (e.g., CU sizes).
        all_y_data (list of lists): A list containing the multiple y-data lists 
                                  (e.g., [precision_data, recall_data, f1_data]).
        all_y_labels (list of str): A list of the labels for the legend 
                                  (e.g., ['Precision', 'Recall', 'F1-Score']).
        title (str): The main title for the plot.
        y_label (str): The label for the y-axis (e.g., 'Score').
        filename (str): The name of the file to save the plot.
    """
    
    plt.figure(figsize=(10, 6)) # Create one new figure

    # Loop through each set of data and plot it on the *same* figure
    # The 'label' parameter is used by plt.legend()
    for y_data, label in zip(all_y_data, all_y_labels):
        plt.plot(x_data, y_data, marker='o', linestyle='-', label=label)

    # --- Style the combined plot ---
    
    # Set titles and labels
    plt.title(title, fontsize=20)
    plt.xlabel('CU size', fontsize=18)
    plt.ylabel(y_label, fontsize=18)
    
    # Set axis limits and ticks
    plt.ylim(0, 1.1)
    plt.xticks(x_data) # Ensure all x_data points are shown as ticks
    plt.xlim(1, max(x_data)+1)  # Set x-axis limits
    
    # Add grid and legend
    plt.grid(True)
    plt.legend(fontsize=16) # This command adds the legend
    
    # Save the plot to a file
    plt.savefig('/tmp/' + filename)
    print(f"Plot saved as {filename}")
    
    # Close the figure to free up memory
    plt.close()



inputs = Path(sys.argv[1])  # Path to the input JSON file

precision_scores = []
recall_scores = []
accuracy_scores = []
f1_scores = []

for f in sorted(inputs.iterdir(), key=lambda x: int(x.name.split('-')[1].split('.')[0].strip())):
    with open(f, 'r') as file:
        plot = load(file)

    # 1. Unpack the data into separate lists
    precision_scores.append(plot['precision'])
    recall_scores.append(plot['recall'])
    accuracy_scores.append(plot['accuracy'])
    f1_scores.append(plot['f1'])

# 2. Create an x-axis (e.g., steps, epochs, or just an index)
# This will be a list of numbers from 2 to 20
steps = list(range(2, len(precision_scores)+2))


# 4. Generate the four plots
create_metric_plot(steps, precision_scores, 
                   'Precision Scores Over CUs\' Size', 'Precision', 'precision_plot.png')

create_metric_plot(steps, recall_scores, 
                   'Recall Scores Over CUs\' Size', 'Recall', 'recall_plot.png')

create_metric_plot(steps, accuracy_scores, 
                   'Accuracy Scores Over CUs\' Size', 'Accuracy', 'accuracy_plot.png')
\
create_metric_plot(steps, f1_scores, 
                   'F1-Scores Over CUs\' Size', 'F1-Score', 'f1_plot.png')

# 5. Put the y-data and labels into their own lists
all_metrics_data = [precision_scores[1:], recall_scores[1:], f1_scores[1:], accuracy_scores[1:]]
all_metric_labels = ['Precision', 'Recall', 'F1-Score', 'Accuracy']

# 4. Define a main title and filename
title = "LibSeeker vs. CU Size Threshold"
filename = "all_metrics_comparison.png"


# --- Call the Function ---
create_metrics_plot_row(
    x_data=list(range(2, len(precision_scores)+1)),
    all_y_data=all_metrics_data,
    all_y_labels=all_metric_labels,
    main_title=title,
    filename=filename
)

create_combined_metric_plot(
    x_data=list(range(2, len(precision_scores)+1)),
    all_y_data=all_metrics_data,
    all_y_labels=all_metric_labels,
    title=title,
    y_label='Score',
    filename='combined_metrics_plot.png'
)