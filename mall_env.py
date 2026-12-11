#Define the shared robot class
#last modified by christer henrysson 11/27/2026

import numpy as np
from mall_wing_left import build_mall_wing_left
from mess_generators import random_mess_generator
from mappo_robot import WalkingDistance


class MallEnv:

    def __init__(self, num_robots=3, num_drones=3,
                 mess_frequency=10, max_steps=1000, seed=42, shared_reward=0.5):
        #Create the first mall in training

        #Store the simulation settings
        self.num_robots = num_robots
        self.num_drones = num_drones
        self.mess_frequency = mess_frequency
        self.max_steps = max_steps

        #How much of the cleaning reward is shared between all cleaners
        #0 means only the cleaner who cleaned gets it, 1 means every cleaner gets it
        self.shared_reward = shared_reward

        #Create the random number generator
        self.rng = np.random.default_rng(seed)

        #Keep track of the current timestep
        self.timestep = 0
        self.cleaned_messes = 0

        #Build the mall and generate the agents
        self.mall, self.messes, self.cleaning_robots, self.surv_drones = build_mall_wing_left(
            num_robots, num_drones, rng=self.rng, use_mappo=True)

        #Store all reported messes
        self.spotted_messes = []

        #Find all accessible locations
        self.open_spots = set(map(tuple, np.argwhere(self.mall == 0).tolist()))

        #Combine all agents into one list
        self.agents = self.cleaning_robots + self.surv_drones

        #Store the last timestep a drone visited each spot
        self.last_visit = np.zeros(self.mall.shape)

        #Store which cleaner has dibs on which mess
        self.claims = {}
        self.dibs_called = 0

        #Store the walking distances around the walls
        self.paths = WalkingDistance(self.open_spots, self.mall.shape)

    def reset(self, seed=None):
        #this function makes turns a existing mall into a new mall

        #Reset the random number generator if a seed is provided
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)


        #Reset the timestep
        self.timestep = 0
        self.cleaned_messes = 0

        #Rebuild the mall and generate new agent positions
        self.mall, self.messes, self.cleaning_robots, self.surv_drones = build_mall_wing_left(
            self.num_robots, self.num_drones, rng=self.rng, use_mappo=True
        )

        #Clear all previously reported messes
        self.spotted_messes = []

        #Find all accessible locations
        self.open_spots = set(map(tuple, np.argwhere(self.mall == 0).tolist()))

        #Update the list with the newly generated agents
        self.agents = self.cleaning_robots + self.surv_drones

        #Reset the drone exploration tracker
        self.last_visit = np.zeros(self.mall.shape)

        #Clear all dibs
        self.claims = {}
        self.dibs_called = 0

        #Store the walking distances around the walls
        self.paths = WalkingDistance(self.open_spots, self.mall.shape)

        #Return the starting observations for MAPPO
        return self.get_observations()

    #Drone exploration settings
    STALE_CAP = 100 #how many steps until a spot counts as fully unchecked
    EXPLORE_BONUS = 0.05 #the most reward a drone gets for visiting a spot
    BLOCK = 7 #size of each block in the small map (51x50 becomes 8x8)

    def staleness_map(self):
        #make a small map of how long its been since a drone visited each area

        #Get how long since each spot was visited, between 0 and 1
        stale = np.minimum(self.timestep - self.last_visit, self.STALE_CAP) / self.STALE_CAP
        #Ignore walls and stands
        stale = np.where(self.mall == 0, stale, 0.0)

        #Get the dimensions of the mall
        rows, cols = stale.shape
        b = self.BLOCK
        #Average each block into one number
        coarse = []
        for r in range(0, rows, b):
            for c in range(0, cols, b):
                coarse.append(float(stale[r:r + b, c:c + b].mean()))

        #Return the small map
        return coarse

    def get_observations(self):
        #go through and give each robot the surroundings and get back its ovservation

        #Create a list to store every agent's observation
        observations = []

        #Collect observations from all cleaning robots
        for robot in self.cleaning_robots:
            observations.append(robot.observe(
                self.mall, self.messes, self.spotted_messes,
                self.claims, self.cleaning_robots, self.paths
            ))

        #Collect observations from all surveillance drones
        #Get the map of unvisited areas once for all drones
        coarse_staleness = self.staleness_map()
        for drone in self.surv_drones:
            observations.append(drone.observe(
                self.mall, self.messes, self.spotted_messes
            ) + coarse_staleness)

        #Return all agent observations to MAPPO
        return observations

    def step(self, actions):
        #apply the actions to each agent, and create new messes

        rewards = []

        #Remove any dibs that have run out
        for mess in list(self.claims):
            if self.claims[mess][1] <= self.timestep:
                del self.claims[mess]

        #Count how many messes each cleaner cleans this step
        cleaned_this_step = [0] * self.num_robots

        #Loop through each agent using its index
        for i in range(len(self.agents)):

            #Get the agent and its corresponding action
            agent = self.agents[i]
            action = actions[i]
            mess_count_before = (
                np.count_nonzero(self.messes) if i < self.num_robots else 0
            )

            if i < self.num_robots:
                reward = agent.steps( #run the cleaners steps function with this action
                    self.open_spots,
                    self.messes,
                    self.spotted_messes,
                    action,
                    self.claims,
                    self.timestep,
                    self.paths
                )

                #Count if this cleaner called dibs
                if agent.called_dibs:
                    self.dibs_called += 1

                #Count the messes this cleaner cleaned
                cleaned = mess_count_before - np.count_nonzero(self.messes)
                cleaned_this_step[i] = cleaned
                self.cleaned_messes += cleaned
            else:
                reward = agent.steps( #run the drones steps function with this action
                    self.open_spots,
                    self.messes,
                    self.spotted_messes,
                    action
                )

                #Give the drone a bonus for visiting a spot that hasnt been checked in a while
                stale = min(self.timestep - self.last_visit[agent.row, agent.col], self.STALE_CAP)
                reward += self.EXPLORE_BONUS * stale / self.STALE_CAP

                #Mark the spot as visited
                self.last_visit[agent.row, agent.col] = self.timestep

            rewards.append(reward) #append the reward recieved from that action

        #Share the cleaning reward: each cleaner gives up part of its own and gets the same part of everyone elses
        for i in range(self.num_robots):
            rewards[i] += self.shared_reward * self.cleaning_robots[i].CLEAN_REWARD * (sum(cleaned_this_step) - cleaned_this_step[i])

        self.mall, self.messes, new_mess = random_mess_generator( #create a new mess if on the right step
            self.mall,
            self.messes,
            self.timestep,
            self.mess_frequency,
            self.rng
        )

        #Forget the walking distances for messes that have been cleaned
        self.paths.forget(set(self.spotted_messes))

        self.timestep += 1

        done = self.timestep >= self.max_steps

        observations = self.get_observations()

        return observations, rewards, done

    def get_state(self):
        #get the whole state for the judge

        #Get the dimensions of the mall
        rows, cols = self.mall.shape

        #Create a list to store the global state
        state = []

        #Add the positions of every agent
        for agent in self.agents:
            state.extend([agent.row / rows, agent.col / cols])

        #Add all actual messes, including undiscovered ones
        state.extend(self.messes.astype(float).flatten())

        #Create a map of reported messes
        reported_messes = [0.0] * (rows * cols)

        #Add the locations of reported messes
        for row, col in self.spotted_messes:
            reported_messes[row * cols + col] = 1.0

        state.extend(reported_messes)

        #Create a map of messes that a cleaner has dibs on
        claimed_messes = [0.0] * (rows * cols)
        for row, col in self.claims:
            claimed_messes[row * cols + col] = 1.0
        state.extend(claimed_messes)

        #Walls are not added since they are the same every episode

        #Return the global state for the critic
        return state
