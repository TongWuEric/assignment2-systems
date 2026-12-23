import torch
import torch.distributed as dist
##Sharding strategy: each rank has full model parameters but only shard the "optimizer state parameters"
#since there is no optimizer state in the param_group and in order to shard optimizer state, we need to shard the model parameters to put into different local optimizer so that implicitly shard the optimizer state
#when you construct a PyTorch optimizer from those params, it creates state like exp_avg and exp_avg_sq for each parameter
#So in practice, to shard optimizer state, you must choose which parameters go into each local optimizer
#That means the sharding is achieved by splitting the params given to the local optimizer, and the optimizer state is implicitly sharded because it is created per-parameter
class OptimizerStateSharding(torch.optim.Optimizer):
    def __init__(self, params, optimizer_cls, **kwargs):
        self._opt_class = optimizer_cls
        self.optimizer = None
        self._defaults = kwargs.copy()
        self._all_params = []
        self._owner = {}
        self.counter = 0
        if dist.is_available() and dist.is_initialized():
            self.world_size = dist.get_world_size()
            #get current rank, in the testing it does mp.spawn to init multi thread,each thread has one optimizer
            self.rank = dist.get_rank()
        else:
            self.world_size = 1
            self.rank = 0
        #in Python, the super() function is used to access and call methods from a parent or sibling class inside a child class. It dynamically delegates method calls to a superclass, promoting code reusability and clean object-oriented programming (OOP)
        #The most common use case is calling a parent class's __init__ constructor method to initialize inherited attributes
        #If you define an __init__ method in a child class, it completely overrides the parent class constructor. If you do not call super().__init__() explicitly, the parent's initialization code will not run.
        #If your child class does not define its own __init__ method at all, Python will automatically inherit the parent's __init__ method.
        super().__init__(params, self._defaults.copy())

    def step(self, closure=None, **kwargs):
        with torch.no_grad():
            #do the step directly with currently assigned paramters in add_param_group
            self.optimizer.step(closure, **kwargs)
            if self.world_size > 1 or not dist.is_initialized():
                #then send and receive paramters to/from other ranks
                for p in self._all_params: 
                    #p.data is Data to be sent if src is the rank of current process, and tensor to be used to save received data otherwise
                    dist.broadcast(p.data, src=self._owner[p])
    
    def add_param_group(self, param_group: dict[str, any]):
        #add_param_group is a PyTorch optimizer method used to add a new set of model parameters with custom hyperparameter settings (like a unique learning rate or weight decay) to an existing optimizer
        #opt.add_param_group({'params': model.layer2.weight, 'lr': 0.001})
        #This is called during construction of the sharded optimizer by
        # the super-class constructor and may also be called during training (e.g., for gradually
        # unfreezing layers in a model). As a result, this method should handle assigning the model’s
        # parameters among the ranks.
        super().add_param_group(param_group)
        local_params = []
        #param_group has model parameters and parameters like lr
        #for each thread it will do  this add_param_group function but we will only collect the parameter for the current rank to send to optimizer
        #although param_group["params"] is not optimizer state. It is a reference to the model’s actual nn.Parameter objects.
        #the model still owns all parameters. the optimizer only gets a subset of those parameter objects for the current rank
        # the optimizer state (like momentum, variance, etc.) is created only for those subset parameters
        for p in param_group["params"]:
            owner = self.counter % self.world_size
            self._owner[p] = owner
            self._all_params.append(p)
            if owner == self.rank:
                local_params.append(p)
            self.counter += 1
        print(param_group.items())
        if local_params:
            inner_group = {k : v for k, v in param_group.items() if k != "params"}
            inner_group["params"] = local_params
            if self.optimizer is None:
                self.optimizer = self._opt_class(local_params, **self._defaults)
            else: 
                #add the paramters that belongs to current rank
                self.optimizer.add_param_group(inner_group)
