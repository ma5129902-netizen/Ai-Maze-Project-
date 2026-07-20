import numpy as np
import random
import matplotlib.pyplot as plt
from collections import deque


maze = (np.array
([
    [0,0,1,0,0],
    [1,0,1,0,1],
    [0,0,0,0,0],
    [0,1,1,1,0],
    [0,0,0,1,0]
]))

start = (0, 0)
goal = (4, 4)


def bfs(maze, start, goal):
    rows, cols = maze.shape
    queue = deque([(start, [start])])
    visited = set([start])

    directions = [(-1,0),(1,0),(0,-1),(0,1)]

    while queue:
        (x, y), path = queue.popleft()

        if (x, y) == goal:
            return path

        for dx, dy in directions:
            nx, ny = x + dx, y + dy

            if 0 <= nx < rows and 0 <= ny < cols:
                if maze[nx][ny] == 0 and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append(((nx, ny), path + [(nx, ny)]))

    return None


moves = [(-1,0),(0,1),(1,0),(0,-1)]

def simulate(chromosome):
    x, y = start
    for gene in chromosome:
        dx, dy = moves[gene]
        nx, ny = x + dx, y + dy
        if 0 <= nx < 5 and 0 <= ny < 5 and maze[nx][ny] == 0:
            x, y = nx, ny
    return (x, y)

def fitness(chromosome):
    end = simulate(chromosome)
    dist = abs(end[0]-goal[0]) + abs(end[1]-goal[1])

    if end == goal:
        return 1000
    return 1/(dist+1)

def create_population(size, length):
    return [[random.randint(0,3) for _ in range(length)] for _ in range(size)]

def select(pop, fits):
    return random.choices(pop, weights=fits, k=2)

def crossover(p1, p2):
    point = random.randint(0, len(p1)-1)
    return p1[:point] + p2[point:]

def mutate(ch, rate=0.05):
    for i in range(len(ch)):
        if random.random() < rate:
            ch[i] = random.randint(0,3)
    return ch

def run_ga():
    pop = create_population(20, 10)

    for _ in range(30):
        fits = [fitness(c) for c in pop]
        new_pop = []

        for _ in range(50):
            p1, p2 = select(pop, fits)
            child = crossover(p1, p2)
            child = mutate(child)
            new_pop.append(child)

        pop = new_pop

    best = max(pop, key=fitness)
    return best


def chromosome_to_path(ch):
    path = [start]
    x, y = start

    for gene in ch:
        dx, dy = moves[gene]
        nx, ny = x + dx, y + dy
        if 0 <= nx < 5 and 0 <= ny < 5 and maze[nx][ny] == 0:
            x, y = nx, ny
            path.append((x,y))

    return path

def plot(bfs_path, ga_path):
    plt.imshow(maze, cmap='gray')

    if bfs_path:
        x, y = zip(*bfs_path)
        plt.plot(y, x, 'b', linewidth=4, label="BFS")

    if ga_path:
        x, y = zip(*ga_path)
        plt.plot(y, x, 'r', linewidth=2, label="GA")

    plt.legend()
    plt.show()


bfs_path = bfs(maze, start, goal)
best_chromosome = run_ga()
ga_path = chromosome_to_path(best_chromosome)

print("BFS Path:", bfs_path)
print("GA End:", simulate(best_chromosome))
print("GA Path:", ga_path)


plot(bfs_path, ga_path)