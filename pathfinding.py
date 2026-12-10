"""
Defines all algorithms needed for pathfinding for our deterministic policies 

Last modified on November 27th, 2026 by M. H. Kent
"""

from collections import deque


def bfs(open_spots, start, target):
    """
    Finds the shortest path between two cells using breadth-first search
    Returns a list of coordinates forming the shortest path and None if no path exist
    Returns None if no path exists.

    open_spots: Array of accessible mall coordinates
    start: Starting coordinates (row, col)
    target: Target coordinates (row, col)
    """
    #Convert coordinates into tuples
    start = tuple(start)
    target = tuple(target)
    
    #Convert accessible locations into a set
    valid_spots = set(map(tuple, open_spots))

    #Ensure the start and target are accessible
    if start not in valid_spots or target not in valid_spots:
        return None

    #Define possible movements
    moves = ((-1, 0), (1, 0), (0, -1), (0, 1))

    #Initialize the queue
    queue = deque([start])

    #Keep track of visited cells
    visited = {start}

    #Keep track of the previous cell
    previous = {}

    #Run breadth-first search
    while queue:

        #Get the first cell in the queue
        current = queue.popleft()

        #Check if the target has been reached
        if current == target:

            #Reconstruct the shortest path
            path = [target]

            while path[-1] != start:
                path.append(previous[path[-1]])

            return path[::-1]

        #Explore neighbouring cells
        for row_move, col_move in moves:
            neighbour = (current[0] + row_move, current[1] + col_move)
            #Check if the cell is accessible and unvisited
            if neighbour in valid_spots and neighbour not in visited:
                visited.add(neighbour)
                previous[neighbour] = current
                queue.append(neighbour)

    #No path exists
    return None