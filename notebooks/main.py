import numpy as np

class Employee:
    def __init__(self, name, age, exp, salary):
        self.name = name
        self.age = age
        self.exp = exp
        self.salary = salary

    def greet(self):
        print(f"hello my name is {self.name} and I am {self.age} years old")

class Developer(Employee):
    def __init__(self, name, age, exp, salary, ability):
        super().__init__(name, age, exp, salary)
        self.ability = ability




p1 = Developer("Joel", 19, 2, 60_000, "very good")
p1.greet()

print(np.ones((3,1)))

