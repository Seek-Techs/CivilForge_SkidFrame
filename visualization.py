import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import json
import geometry  # Import your updated geometry file

def plot_model(config_path='config.json'):
    # 1. Load your settings
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # 2. Build the frame using your new calibrated logic
    fr = geometry.build_frame(config)
    
    # 3. Setup the 3D Plot (The "STAAD" View)
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    for el in fr.elements:
        # Extract coordinates
        x = [el.ni.x, el.nj.x]
        y = [el.ni.y, el.nj.y]
        z = [el.ni.z, el.nj.z]
        
        # Color code by member type
        if "Col" in el.label: color = 'black'
        elif "Base" in el.label: color = 'blue'
        elif "UC" in el.label: color = 'red'
        else: color = 'green'
        
        ax.plot(x, z, y, color=color, linewidth=2, label=el.label if el.id == 0 else "")

    ax.set_xlabel('Length (X) [mm]')
    ax.set_ylabel('Width (Z) [mm]')
    ax.set_zlabel('Height (Y) [mm]')
    plt.title(f"Structural Preview: {config['project']['name']}")
    
    # Adjust view angle to look like a standard isometric drawing
    ax.view_init(elev=20, azim=-45)
    plt.show()

if __name__ == "__main__":
    plot_model()