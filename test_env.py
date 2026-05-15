from environment import CloudEnv

env=CloudEnv()

state,_=env.reset()

print(state)


for i in range(5):

    action=env.action_space.sample()

    state,reward,done,_,_=env.step(
        action
    )

    print(

        "State:",state,

        "Reward:",reward

    )
    
    ##CPU,Memory,Network,VM,Workload 
    ## reward= 100 - (CPU+Memory)/2