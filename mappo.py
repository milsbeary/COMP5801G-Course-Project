#Define the shared robot class
#last modified by christer henrysson 11/27/2026
import torch
import torch.nn as nn


class Actor(nn.Module):
    def __init__(self,obs_size,action_size):
        super().__init__() #initialize the neural network 

        #create the actor neural network

        self.network = nn.Sequential(
            nn.Linear(obs_size,128),
            nn.ReLU(),
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Linear(128,action_size)
        )

    def forward(self, observation):
        #Pass the observation through the actor network
        return self.network(observation)


class Critic(nn.Module):
    def __init__(self,state_size,num_agents):
        super().__init__() #initialize the neural network 

        #create the critic neural network

        self.network = nn.Sequential(
            nn.Linear(state_size,128),
            nn.ReLU(),
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Linear(128,num_agents)
        )

    def forward(self, state):
        #Pass the state through the critic network
        return self.network(state)



class MAPPO:
    def __init__(self,env):

        #stores the enviorment
        self.env = env

        #get the numbers
        self.num_robots = env.num_robots
        self.num_drones = env.num_drones
        self.num_agents = len(env.agents)

        #get the observation sizes from the enviorment
        sample_obs = env.reset()
        cleaner_obs_size = len(sample_obs[0]) #size of a cleaners observation
        drone_obs_size = len(sample_obs[-1]) #size of a drones observation

        #critic state size:
        state_size = len(env.get_state())  #just the length of the state stored in enviorment

        #Share one policy among cleaners and another among drones
        #get how many actions each type of agent has
        #cleaners have 2 outputs: the 5 moves and the dibs choice (no dibs, mess 1, 2 or 3)
        self.num_moves = len(env.surv_drones[0].ACTIONS)
        cleaner_actions = self.num_moves + env.cleaning_robots[0].NUM_CHOICES + 1
        drone_actions = len(env.surv_drones[0].ACTIONS)

        self.actors = [
            Actor(cleaner_obs_size, cleaner_actions),
            Actor(drone_obs_size, drone_actions),
        ]

        #create the centralized critic
        self.critic = Critic(state_size,self.num_agents)

        #training hyper parameters
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.clip_epsilon = 0.2
        self.learning_rate = 0.0001 #smaller steps so one bad update cant wreck the policy
        self.epochs = 4 #how many times we train on each batch
        self.target_kl = 0.015 #stop training on a batch early if the policy changes more then this
        self.episodes_per_update = 2 #how many episodes to collect before each update
        self.minibatch_size = 256 #how many samples are used in each update
        self.max_grad_norm = 0.5 #the biggest the gradient is allowed to be
        self.entropy_coef = 0.01 #how much to encourage exploring

        self.actor_optimizers = []
        #create the optimizer to update the network weights
        for actor in self.actors:
            self.actor_optimizers.append(
                torch.optim.Adam(actor.parameters(),lr=self.learning_rate)
            )
        

        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=self.learning_rate
        )

    def get_distributions(self, actor_index, logits):
        #Turn the action scores into probability distrabutions
        #cleaners get one for the move and one for the dibs choice, drones just get the move
        if actor_index == 0:
            return [
                torch.distributions.Categorical(logits=logits[..., :self.num_moves]),
                torch.distributions.Categorical(logits=logits[..., self.num_moves:]),
            ]
        return [torch.distributions.Categorical(logits=logits)]

    def get_log_prob(self, distributions, actions):
        #The log probability of an action is the sum of the log probabilities of each part
        if len(distributions) == 1:
            return distributions[0].log_prob(actions)
        return sum(d.log_prob(actions[..., k]) for k, d in enumerate(distributions))

    def select_actions(self, observations):
        #mappo selecting a action

        actions = []
        log_probs = []


        #loops through every agent
        for i in range (self.num_agents):
            observation = torch.tensor(
                observations[i], dtype=torch.float32
            )

            with torch.no_grad():
                actor_index = 0 if i < self.num_robots else 1
                logits = self.actors[actor_index](observation)

                #turns the raw scores into a distrabution of probabilities
                distributions = self.get_distributions(actor_index, logits)

                #takes a random action based on the probabilities (one for each part)
                action = torch.stack([d.sample() for d in distributions]) if actor_index == 0 else distributions[0].sample()
                


                #calulate the log proability of the action
                log_prob = self.get_log_prob(distributions, action)


            #saves what actions and the probability of that action was chosen
            #cleaners save (move, dibs choice), drones save just the move
            actions.append(tuple(action.tolist()) if actor_index == 0 else action.item())
            log_probs.append(log_prob.item())

        #return the selected action and log probability
        return(actions,log_probs)

    def get_critic_values(self):
        #get the global state of the mall
        state = self.env.get_state()

        #convert the state into a pytorch tensor
        state = torch.tensor(state, dtype=torch.float32)

        #send in the state to the critic to get the values
        with torch.no_grad():
            values = self.critic(state)

        return values.tolist()


    def collect_experience_from_single_run(self):

        #reset the enviorment and get starting observations
        observations = self.env.reset()

        #list to store experiences
        experiences = []

        done = False

        while not done:
            #get the current global state
            state = self.env.get_state()


            #choose an action for every agent
            actions,log_probs = self.select_actions(observations)

            #get the critics predicted future rewards
            values = self.get_critic_values()

            #execute the aciton in the simulation
            next_observations, rewards, done = self.env.step(actions)

            #stores everything needed for training
            experiences.append({
                "observations": observations,
                "state": state,
                "actions": actions,
                "log_probs":log_probs,
                "values": values,
                "rewards": rewards,
                "done": done
            })

            #update the observations for the next time step
            observations = next_observations

        return experiences


    def compute_advantages(self,experiences):

        #store advantages and target returns

        advantages = []
        returns = []

        #Initialize the advantage for each agent
        gae = torch.zeros(self.num_agents)

        #this is a list the size of all agents to store there next values initialized to zero because it starts at the end
        next_values = torch.zeros(self.num_agents)

        for t in range(len(experiences) -1,-1,-1):
            #get actual rewards and critic predictions
            rewards = torch.tensor(experiences[t]["rewards"],dtype=torch.float32)
            values = torch.tensor(experiences[t]["values"],dtype=torch.float32)

            #calculate the difference between expected and observed outcomes
            delta = rewards + self.gamma * next_values - values

            #calculate the advantage using current and future predictions
            gae = delta + self.gamma * self.gae_lambda * gae

            #Store the advantages and critic training targets
            advantages.insert(0, gae.tolist())
            returns.insert(0, (gae + values).tolist())

            #Store the values for the previous timestep's calculation
            next_values = values

        return advantages, returns

    def update_actors(self, experiences,advantages):
        #Train one shared actor for each type of agent
        agent_groups = (
            range(self.num_robots),
            range(self.num_robots, self.num_agents),
        )

        for actor_index, agent_indices in enumerate(agent_groups):
            if not len(agent_indices):
                continue

            observations = []
            actions = []
            old_log_probs = []
            group_advantages = []

            #Pool rollout data from every agent that shares this actor
            for t in range(len(experiences)):
                for i in agent_indices:
                    observations.append(experiences[t]["observations"][i])
                    actions.append(experiences[t]["actions"][i])
                    old_log_probs.append(experiences[t]["log_probs"][i])
                    group_advantages.append(advantages[t][i])

            #convert the training data into tensors
            observations  = torch.tensor(observations, dtype=torch.float32)
            actions = torch.tensor(actions,dtype=torch.long)
            old_log_probs = torch.tensor(old_log_probs,dtype=torch.float32)
            group_advantages = torch.tensor(group_advantages,dtype=torch.float32)

            

            #normalize the advantages so the updates stay stable
            group_advantages = (group_advantages - group_advantages.mean()) / (group_advantages.std() + 1e-8)

            #get the total number of samples
            num_samples = len(actions)

            #Train the actor multiple times using the collected experience
            for epoch in range(self.epochs):

                #stop early if the policy already changed too much
                if epoch > 0 and self.approx_kl(actor_index, observations, actions, old_log_probs) > self.target_kl:
                    break

                #shuffle the samples
                permutation = torch.randperm(num_samples)

                #train on one small batch of samples at a time
                for start in range(0, num_samples, self.minibatch_size):
                    batch = permutation[start:start + self.minibatch_size]

                    #get the current actors action scores (including the ones updated during this training)
                    logits = self.actors[actor_index](observations[batch])

                    #create the updated action probability distrabution
                    distributions = self.get_distributions(actor_index, logits)

                    #calculate the new log probabilities of the original actions 
                    new_log_probs = self.get_log_prob(distributions, actions[batch])

                    #calculate how much the action probabilities have changed
                    ratio = torch.exp(new_log_probs - old_log_probs[batch])

                    #calculate the normal policy objective
                    objective = ratio * group_advantages[batch]

                    #calculate the clipped policy objective
                    clipped_objective = torch.clamp(
                        ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon
                    ) * group_advantages[batch]

                    #Encourage the agent to explore different actions
                    entropy = sum(d.entropy() for d in distributions).mean()

                    #Calculate PPO loss with exploration incentive
                    loss = -torch.min(objective, clipped_objective).mean() - self.entropy_coef * entropy

                    #clear gradient from previous update
                    self.actor_optimizers[actor_index].zero_grad()

                    #calculate the new gradient
                    loss.backward()

                    #stop the gradient from getting too big
                    nn.utils.clip_grad_norm_(self.actors[actor_index].parameters(), self.max_grad_norm)

                    #update the actors neural network weights
                    self.actor_optimizers[actor_index].step()


    def approx_kl(self, actor_index, observations, actions, old_log_probs):
        #estimate how much the policy has changed since the experience was collected
        with torch.no_grad():
            logits = self.actors[actor_index](observations)
            new_log_probs = self.get_log_prob(self.get_distributions(actor_index, logits), actions)
            return (old_log_probs - new_log_probs).mean().item()

    def update_critic(self,experiences, returns):

        #stores the global state from every timestep

        states = []

        #go through every experience timestep and save the states
        for t in range(len(experiences)):
            states.append(experiences[t]["state"])

        #convert the states and target returns into tensors
        states = torch.tensor(states, dtype=torch.float32)
        #this is the future rewards each agent will get and we use this in comparison to what are training critic guesses
        returns = torch.tensor(returns,dtype=torch.float32)

        #get the total number of samples
        num_samples = len(states)

        #train the critic multiple times using collected experience
        for epoch in range(self.epochs):

            #shuffle the samples
            permutation = torch.randperm(num_samples)

            #train on one small batch of samples at a time
            for start in range(0, num_samples, self.minibatch_size):
                batch = permutation[start:start + self.minibatch_size]

                #get the critics current prediction for each state
                values = self.critic(states[batch])

                #caclulate the mean sqaured error between preditction and the targets aka the returns
                loss = ((values - returns[batch]) ** 2).mean()

                #clear gradient from previous update
                self.critic_optimizer.zero_grad()

                #calculate the new gradient
                loss.backward()

                #stop the gradient from getting too big
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)

                #update the critics neural network weights
                self.critic_optimizer.step()


    def train(self, episodes, checkpoint_path=None, best_path="mappo_best.pt"):

        #store how many messes were cleaned each episode
        self.cleaned_history = []

        #store the best average so we can save the best model
        best_average = -1

        #lower the learning rate a little bit every update until it reaches zero at the end
        num_updates = (episodes + self.episodes_per_update - 1) // self.episodes_per_update
        schedulers = [
            torch.optim.lr_scheduler.LambdaLR(optimizer, lambda u: 1 - u / num_updates)
            for optimizer in self.actor_optimizers + [self.critic_optimizer]
        ]

        episode = 0

        #loop through the training episodes
        while episode < episodes:

            #store the experiences and advantages from all the episodes in this update
            all_experiences = []
            all_advantages = []
            all_returns = []

            #collect a few episodes before updating
            for _ in range(min(self.episodes_per_update, episodes - episode)):

                #run the simulation and get experiences from a single run
                experiences = self.collect_experience_from_single_run()

                #calculate advantages and target returns from that game
                advantages, returns = self.compute_advantages(experiences)

                #add them to the batch
                all_experiences += experiences
                all_advantages += advantages
                all_returns += returns

                #Calculate the total reward for the cleaners and the drones
                cleaner_reward = 0
                drone_reward = 0

                #sum up the rewards from every timestep
                for experience in experiences:
                    cleaner_reward += sum(experience["rewards"][:self.num_robots])
                    drone_reward += sum(experience["rewards"][self.num_robots:])

                #save the messes cleaned and get the last 20 episodes
                self.cleaned_history.append(self.env.cleaned_messes)
                recent = self.cleaned_history[-20:]
                average = sum(recent) / len(recent)

                episode += 1

                #Display the training progress
                print(
                    f"Episode {episode}/{episodes} | "
                    f"cleaner R {cleaner_reward:7.2f} | drone R {drone_reward:7.2f} | "
                    f"cleaned {self.env.cleaned_messes:2d} | dibs {self.env.dibs_called:3d} | "
                    f"avg cleaned (last 20) {average:.2f}"
                )

                #Save the best model so far (only once we have 20 episodes to average)
                if best_path and len(self.cleaned_history) >= 20 and average > best_average:
                    best_average = average
                    self.save(best_path)
                    print(f"  new best model saved (avg cleaned {average:.2f})")

                #Save the model every 50 episodes
                if checkpoint_path and episode % 50 == 0:
                    self.save(checkpoint_path)

            #train the indvidual actors
            self.update_actors(all_experiences, all_advantages)

            #train critic
            self.update_critic(all_experiences, all_returns)

            #lower the learning rate
            for scheduler in schedulers:
                scheduler.step()

    

    def save(self, filename):
        #Create a list to store each actor's weights
        actor_weights = []

        #Get the trained weights of every actor
        for actor in self.actors:
            actor_weights.append(actor.state_dict())

        #Save the actor and critic weights to a file
        torch.save({
            "actors": actor_weights,
            "critic": self.critic.state_dict()
        }, filename)

    def load(self, filename):

        #Load the saved neural network weights
        saved_model = torch.load(filename, weights_only=True)
        saved_actors = saved_model["actors"]

        if len(saved_actors) != len(self.actors):
            raise ValueError(
                "Checkpoint does not contain shared cleaner and drone policies; "
                "retrain it with the current code."
            )

        #Load the shared cleaner and drone policies
        for actor, actor_weights in zip(self.actors, saved_actors):
            actor.load_state_dict(actor_weights)

        #Load the centralized critic's weights
        self.critic.load_state_dict(saved_model["critic"])



            






