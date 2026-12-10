#Define the shared robot class
#last modified by christer henrysson 11/25/2026
import numpy as np


def local_patch(grid, row, col, radius, pad_value):
    #Get the square of cells around a position and flatten it into a list
    #cells outside the mall get filled with the pad value
    size = 2 * radius + 1
    patch = np.full((size, size), pad_value, dtype=float)

    #Find the part of the square that is inside the mall
    rows, cols = grid.shape
    top, bottom = max(0, row - radius), min(rows, row + radius + 1)
    left, right = max(0, col - radius), min(cols, col + radius + 1)

    #Copy only that part instead of padding the whole mall
    patch[top - (row - radius):bottom - (row - radius),
          left - (col - radius):right - (col - radius)] = grid[top:bottom, left:right]
    return patch.flatten().tolist()


class WalkingDistance:
    #Finds how many steps it takes to walk from any spot to a mess, going around walls
    #The distances to each mess get saved so they only need to be found once

    def __init__(self, open_spots, shape):
        #Store the open spots and the size of the mall
        self.open_spots = open_spots
        self.shape = shape

        #Store the distance map for each mess
        self.maps = {}

    def distance_map(self, mess):
        #Get the distance from every spot to this mess, find it if we havent yet
        if mess not in self.maps:
            #Start every spot as unreachable
            distances = np.full(self.shape, np.inf)
            distances[mess] = 0

            #Spread out from the mess one step at a time (breadth first search)
            frontier = [mess]
            while frontier:
                next_frontier = []
                for row, col in frontier:
                    for row_move, col_move in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        spot = (row + row_move, col + col_move)
                        if spot in self.open_spots and distances[spot] == np.inf:
                            distances[spot] = distances[row, col] + 1
                            next_frontier.append(spot)
                frontier = next_frontier

            self.maps[mess] = distances
        return self.maps[mess]

    def forget(self, keep):
        #Remove the saved maps for messes that are gone
        for mess in list(self.maps):
            if mess not in keep:
                del self.maps[mess]


def walk_distance(paths, mess, row, col):
    #Use the walking distance if we have it, otherwise the straight grid distance
    if paths is None:
        return abs(row - mess[0]) + abs(col - mess[1])
    return paths.distance_map(mess)[row, col]


def cleaner_options(robot, spotted_messes, claims, paths = None, count = 3):
    #Find the messes a cleaner can choose from
    #the first one is its dibs mess if it has one, then the closest messes nobody else has dibs on
    options = []
    if claims:
        for mess, (owner, expire) in claims.items():
            if owner == robot.robot_id and mess in spotted_messes:
                options.append(mess)
        spotted_messes = [m for m in spotted_messes if m not in claims]

    #Sort the rest by walking distance and add the closest ones
    spotted_messes = sorted(spotted_messes, key=lambda s: walk_distance(paths, s, robot.row, robot.col))
    options += spotted_messes[:count - len(options)]
    return options


def cleaner_target(robot, spotted_messes, claims, paths = None):
    #The mess a cleaner goes to is the first option (its dibs mess, otherwise the closest)
    options = cleaner_options(robot, spotted_messes, claims, paths)
    return options[0] if options else None


class Robot:
    #List the action ids shared by all robots
    ACTIONS = (0, 1, 2, 3, 4)
    #Match each action id to a row and column move
    MOVES = (
        (0, 0),   #wait
        (-1, 0),  #up
        (1, 0),   #down
        (0, -1),  #left
        (0, 1),   #right
    )

    #Keep one id count for every robot
    next_id = 0

    def __init__(self, row, col):
        #Give each robot a new id
        self.robot_id = Robot.next_id
        Robot.next_id += 1
        self.row = row
        self.col = col

    def move(self, row_move, col_move, open_spots):
        #Find the robots next position
        new_row = self.row + row_move
        new_col = self.col + col_move
        #Turn the open spots into a set so checking a spot is fast
        if not isinstance(open_spots, set):
            open_spots = set(map(tuple, np.asarray(open_spots).tolist()))
        #Move only when the next spot is open
        if (new_row, new_col) in open_spots:
            self.row = new_row
            self.col = new_col
            return 0.0
        else:
            return -0.05

    def action_move(self, action, open_spots):
        #Reject actions that are not shared robot actions
        if action not in self.ACTIONS:
            raise ValueError(f"Invalid robot action: {action}")

        if action == 0:
            return -0.1

        #Use the action id to find the move
        row_move, col_move = self.MOVES[action]
        return self.move(row_move, col_move, open_spots)


    def get_cordinates(self):
        return [self.row, self.col]


        


#Define the robot that can clean messes
class CleaningRobot(Robot):
    NUM_CHOICES = 3 #how many messes the cleaner can see and call dibs on
    VIEW_RADIUS = 3 #how far the cleaner can see around itself (7x7)
    SHAPING = 0.1 #reward for each step closer to the closest mess
    CLEAN_REWARD = 5 #reward for cleaning a mess
    DIBS_PATIENCE = 10 #how many steps a cleaner can go without getting closer before its dibs runs out

    def has_dibs(self, claims):
        #Check if this cleaner has dibs on a mess
        return any(owner == self.robot_id for owner, expire in (claims or {}).values())

    def call_dibs(self, choice, spotted_messes, claims, timestep, paths = None):
        #Call dibs on one of the messes the cleaner can see (choice 1, 2 or 3)
        #this does not use up the cleaners move
        options = cleaner_options(self, spotted_messes, claims, paths, self.NUM_CHOICES)
        if claims is None or choice > len(options):
            return #nothing to call dibs on

        mess = options[choice - 1]

        #Let go of the old dibs if this is a different mess
        for old_mess, (owner, expire) in list(claims.items()):
            if owner == self.robot_id and old_mess != mess:
                del claims[old_mess]

        #Count it if this is a new dibs
        if claims.get(mess, (None,))[0] != self.robot_id:
            self.called_dibs = True

        #Save the dibs with the time it runs out
        claims[mess] = (self.robot_id, timestep + self.DIBS_PATIENCE)

    def steps(self, open_spots, messes, spotted_messes, action = 0, claims = None, timestep = 0, paths = None):
        #The action is a move and a dibs choice (0 means no dibs)
        move, choice = action if isinstance(action, tuple) else (action, 0)

        #Call dibs first, this does not use up the move
        self.called_dibs = False
        if choice > 0:
            self.call_dibs(choice, spotted_messes, claims, timestep, paths)

        #Walking distance to the mess the cleaner is going to before moving
        target = cleaner_target(self, spotted_messes, claims, paths)
        if target is not None:
            dist_before = walk_distance(paths, target, self.row, self.col)

        reward = super().action_move(move, open_spots)

        #Give a small reward for getting closer to the mess and a penalty for moving away
        if target is not None:
            dist_after = walk_distance(paths, target, self.row, self.col)
            #only give the reward if the mess can be reached
            if np.isfinite(dist_before) and np.isfinite(dist_after):
                reward += self.SHAPING * (dist_before - dist_after)

            #If the cleaner got closer to its dibs mess, give it more time on its dibs
            if claims is not None and dist_after < dist_before and claims.get(target, (None,))[0] == self.robot_id:
                claims[target] = (self.robot_id, timestep + self.DIBS_PATIENCE)

        #Clean the mess if the cleaner is on one
        if messes[self.row, self.col] > 0:
            messes[self.row, self.col] = 0
            coordinates = (self.row, self.col)
            if coordinates in spotted_messes:
                spotted_messes.remove(coordinates)
            #Remove the dibs on this mess since its gone
            if claims is not None:
                claims.pop(coordinates, None)
            reward += self.CLEAN_REWARD

        return reward

        


    def mess_features(self, mess, cleaners, paths, rows, cols):
        #Describe one mess: which way to step to walk there, that it exists,
        #how far it is, how close the closest other cleaner is, and if this cleaner is the closest

        #Find which move (up, down, left, right) gets closest to the mess walking around walls
        my_dist = walk_distance(paths, mess, self.row, self.col)
        spots = [(self.row + row_move, self.col + col_move) for row_move, col_move in self.MOVES[1:5]]
        dists = [walk_distance(paths, mess, r, c) if paths is None or (r, c) in paths.open_spots else np.inf for r, c in spots]
        best_move = [0.0, 0.0, 0.0, 0.0]
        if min(dists) < my_dist:
            best_move[int(np.argmin(dists))] = 1.0

        #Find how close the closest other cleaner is to this mess (walking)
        other_dists = [
            walk_distance(paths, mess, c.row, c.col)
            for c in cleaners if c is not self
        ]
        closest_other = min(other_dists) if other_dists else rows + cols

        return best_move + [
            1.0,
            min(my_dist / (rows + cols), 2.0),
            min(closest_other / (rows + cols), 2.0),
            1.0 if my_dist < closest_other else 0.0,
        ]

    def observe(self, mall, messes, spotted_messes, claims = None, cleaners = (), paths = None):
        #The cleaner observes its own position, its 3 mess choices (its dibs mess first),
        #if it has dibs, and the walls and messes around it.

        rows, cols = messes.shape #rows and columns of all the messes

        observation = [self.row / rows, self.col / cols] #normalizes cordinates of robot and adds it to the list

        #Add what the cleaner knows about each mess it can choose from
        options = cleaner_options(self, spotted_messes, claims, paths, self.NUM_CHOICES)
        for k in range(self.NUM_CHOICES):
            if k < len(options):
                observation.extend(self.mess_features(options[k], cleaners, paths, rows, cols))
            else:
                observation.extend([0.0] * 8) #no mess in this slot

        #Add if this cleaner has dibs on a mess
        observation.append(1.0 if self.has_dibs(claims) else 0.0)

        #Add the walls and messes around the cleaner
        r = self.VIEW_RADIUS
        observation.extend(local_patch(mall != 0, self.row, self.col, r, 1.0))
        observation.extend(local_patch(messes > 0, self.row, self.col, r, 0.0))

        return observation

        

#Define the drone that uses shared robot actions
class SurveillanceDrone(Robot):
    ACTIONS = Robot.ACTIONS
    SPOTTING_RADIUS = 3

    def steps(self, open_spots, messes, spotted_messes, action = 0):
        #Record messes within the drone's spotting radius
        reward = 0
        reward += super().action_move(action,open_spots)
        reward += self.spot(self.SPOTTING_RADIUS,messes,spotted_messes)

 
        #Choose one random action for this step
        
        return reward

    def spot(self, radius,messes,spotted_messes):
        reward = 0
        for row in range(max(0, self.row - radius), min(messes.shape[0], self.row + radius + 1)):
            for col in range(max(0, self.col - radius), min(messes.shape[1], self.col + radius + 1)):
                distance_squared = (row - self.row) ** 2 + (col - self.col) ** 2
                if distance_squared <= radius ** 2 and messes[row, col] > 0:
                    coordinates = (row, col)
                    if coordinates not in spotted_messes:
                        spotted_messes.append(coordinates)
                        reward +=2
        return reward

    VIEW_RADIUS = 5 #how far the drone can see, a bit more then the spotting radius

    def observe(self, mall, messes, spotted_messes):
        #The drone observes its own position, the walls around it,
        #and the messes around it that have not been reported yet.

        #Get the dimensions of the mall
        rows, cols = mall.shape

        #Store the drone's normalized coordinates
        observation = [self.row / rows, self.col / cols]

        #Create a map of messes that have not been reported
        unreported = (messes > 0).astype(float)
        for row, col in spotted_messes:
            unreported[row, col] = 0.0

        #Add the walls and unreported messes around the drone
        r = self.VIEW_RADIUS
        observation.extend(local_patch(mall != 0, self.row, self.col, r, 1.0))
        observation.extend(local_patch(unreported, self.row, self.col, r, 0.0))

        #Return the observation
        return observation
