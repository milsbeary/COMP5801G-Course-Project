"""
Saves a video for the simulation

Last modified on November 26th, 2026 by M. H. Kent
"""

#Import needed libraries
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.animation import FuncAnimation, FFMpegWriter


def get_coordinates(matrix):
    """
    Get the coordinates of all of the objects.

    matrix: The np matrix containing all of the coordinates
    """
    #Find cells containing objects
    coordinates = np.argwhere(matrix > 0)
    
    #Scatter plots expect (x, y)
    return coordinates[:, [1, 0]]


def get_coordinates_spotted_messes(messes, spotted_messes):
    """
    Get the coordinates of spotted messes that are still present.

    messes: The matrix containing current messes
    spotted_messes: The list containing spotted mess coordinates
    """
    coordinates = [
        spot for spot in spotted_messes
        if messes[spot[0], spot[1]] > 0
    ]
    coordinates = np.array(coordinates, dtype=np.int32).reshape(-1, 2)

    #Scatter plots expect (x, y)
    return coordinates[:, [1, 0]]


def get_coordinates_robots(robots):
    """
    Get the coordinates of all robots.

    robots: The list containing all robot objects
    """
    #Collect the coordinates from each robot
    coordinates = []
    for robot in robots:
        coordinates.append(robot.get_cordinates())

    coordinates = np.array(coordinates, dtype=np.int32).reshape(-1, 2)

    #Switch row and column for the plot
    #Scatter plots expect (x, y)
    return coordinates[:, [1, 0]]


def update(frame_index, frames, ax, mess_plot, spotted_mess_plot, robot_plot, drone_plot):
    """
    Update the frame.

    frame_index: Specifies the frame that we are on
    frames: The set of frames
    """
    timestep, messes, spotted_messes, cleaning_robots, surv_drones = frames[frame_index]
    mess_plot.set_offsets(get_coordinates(messes))
    spotted_mess_plot.set_offsets(get_coordinates_spotted_messes(messes, spotted_messes))
    #Draw cleaning robots and surveillance drones
    robot_plot.set_offsets(get_coordinates_robots(cleaning_robots))
    drone_plot.set_offsets(get_coordinates_robots(surv_drones))
    ax.set_title(f"Mall Simulation - Timestep {timestep + 1}")
    return mess_plot, spotted_mess_plot, robot_plot, drone_plot


def save_simulation_video(mall, frames, out_dir, filename="simulation.mp4", fps=20, frame_interval=1):
    """
    Builds the simulation video.

    mall: The mall matrix specifying the mall structure. This is used for plotting 
    frames: all of the frames that will be used for the video of the simulation 
    out_dir: The output dirrectory 
    fps: How many frames we want to run per seccond in the video 
    filename: The name of our video file when we same the simulation
    frame_interval: Include every x-th stored frame, Default is 1 (all frames).
    """

    if frame_interval < 1:
        raise ValueError("frame_interval must be at least 1")

    #Select every x-th frame
    frames = frames[::frame_interval]

    #Set up the static mall
    cmap = ListedColormap(["white", "dimgray", "tan"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(mall, cmap=cmap, norm=norm, interpolation="nearest")

    mess_plot = ax.scatter([], [], c="red", marker="o", s=25, label="Messes")
    spotted_mess_plot = ax.scatter([], [], c="yellow", marker="o", s=25, label="Spotted messes")
    robot_plot = ax.scatter([], [], c="blue", marker="s", s=45, label="Cleaning robots")
    drone_plot = ax.scatter([], [], c="green", marker="^", s=45, label="Surveillance drones")

    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        fargs=(frames, ax, mess_plot, spotted_mess_plot, robot_plot, drone_plot),
        interval=1000/fps,
        blit=False
    )

    animation.save(out_dir / filename, writer=FFMpegWriter(fps=fps))
    plt.close(fig)

#Run the script
if __name__ == "__main__":
    save_simulation_video(mall, frames, out_dir, filename="simulation.mp4", fps=20, frame_interval=1)

