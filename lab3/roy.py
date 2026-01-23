import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class ParticleSwarmOptimization:
    def __init__(self, objective_func, bounds, num_particles=30, max_iter=100, 
                 w=0.729, c1=1.49445, c2=1.49445):
        """
        Инициализация алгоритма роя частиц
        
        Параметры:
        objective_func: целевая функция для минимизации
        bounds: границы поиска [(x1_min, x1_max), (x2_min, x2_max), ...]
        num_particles: количество частиц в рое
        max_iter: максимальное количество итераций
        w: коэффициент инерции
        c1: коэффициент когнитивного компонента
        c2: коэффициент социального компонента
        """
        self.objective_func = objective_func
        self.bounds = np.array(bounds)
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        
        # Размерность задачи
        self.dimensions = len(bounds)
        
        # Инициализация частиц
        self.particles = np.random.uniform(
            self.bounds[:, 0], 
            self.bounds[:, 1], 
            (self.num_particles, self.dimensions)
        )
        
        # Инициализация скоростей
        self.velocities = np.random.uniform(
            -np.abs(self.bounds[:, 1] - self.bounds[:, 0]), 
            np.abs(self.bounds[:, 1] - self.bounds[:, 0]), 
            (self.num_particles, self.dimensions)
        )
        
        # Лучшие позиции каждой частицы
        self.best_particle_positions = self.particles.copy()
        self.best_particle_scores = np.array(
            [self.objective_func(pos) for pos in self.particles]
        )
        
        # Глобальная лучшая позиция
        self.global_best_position = self.best_particle_positions[
            np.argmin(self.best_particle_scores)
        ].copy()
        self.global_best_score = np.min(self.best_particle_scores)
        
        # История для визуализации
        self.history = {
            'global_best': [],
            'best_scores': [],
            'positions': []
        }
    
    def update_particles(self):
        """Одна итерация обновления частиц"""
        # Случайные коэффициенты
        r1 = np.random.random((self.num_particles, self.dimensions))
        r2 = np.random.random((self.num_particles, self.dimensions))
        
        # Обновление скоростей
        cognitive = self.c1 * r1 * (self.best_particle_positions - self.particles)
        social = self.c2 * r2 * (self.global_best_position - self.particles)
        self.velocities = self.w * self.velocities + cognitive + social
        
        # Обновление позиций
        self.particles += self.velocities
        
        # Ограничение позиций границами поиска
        for i in range(self.dimensions):
            self.particles[:, i] = np.clip(
                self.particles[:, i], 
                self.bounds[i, 0], 
                self.bounds[i, 1]
            )
        
        # Оценка новых позиций
        scores = np.array([self.objective_func(pos) for pos in self.particles])
        
        # Обновление лучших позиций частиц
        improved_idx = scores < self.best_particle_scores
        self.best_particle_positions[improved_idx] = self.particles[improved_idx].copy()
        self.best_particle_scores[improved_idx] = scores[improved_idx]
        
        # Обновление глобальной лучшей позиции
        min_score_idx = np.argmin(scores)
        if scores[min_score_idx] < self.global_best_score:
            self.global_best_position = self.particles[min_score_idx].copy()
            self.global_best_score = scores[min_score_idx]
    
    def optimize(self, verbose=True):
        """Основной цикл оптимизации"""
        for iteration in range(self.max_iter):
            self.update_particles()
            
            # Сохранение истории
            self.history['global_best'].append(self.global_best_position.copy())
            self.history['best_scores'].append(self.global_best_score)
            self.history['positions'].append(self.particles.copy())
            
            if verbose and iteration % 10 == 0:
                print(f"Итерация {iteration}: лучший результат = {self.global_best_score:.6f}")
                print(f"Лучшая позиция: {self.global_best_position}")
        
        return self.global_best_position, self.global_best_score


# Пример использования для 2D функции
def rastrigin_function(x):
    """Функция Растригина - тестовая функция с множеством локальных минимумов"""
    A = 10
    return A * len(x) + sum([(xi**2 - A * np.cos(2 * np.pi * xi)) for xi in x])

def sphere_function(x):
    """Сферическая функция - простая выпуклая функция"""
    return sum([xi**2 for xi in x])

def rosenbrock_function(x):
    """Функция Розенброка (банановая функция)"""
    return sum([100 * (x[i+1] - x[i]**2)**2 + (1 - x[i])**2 for i in range(len(x)-1)])


# Пример оптимизации для 2D функции Растригина
if __name__ == "__main__":
    # Настройка параметров
    bounds = [(-5.12, 5.12), (-5.12, 5.12)]  # Границы для 2D
    num_particles = 50
    max_iterations = 100
    
    print("=" * 60)
    print("ПОИСК МИНИМУМА ФУНКЦИИ МЕТОДОМ РОЯ ЧАСТИЦ (PSO)")
    print("=" * 60)
    
    # Создание и запуск оптимизатора
    print("\n1. Оптимизация функции Растригина:")
    pso = ParticleSwarmOptimization(
        objective_func=rastrigin_function,
        bounds=bounds,
        num_particles=num_particles,
        max_iter=max_iterations
    )
    
    best_position, best_score = pso.optimize()
    
    print(f"\nРезультат оптимизации:")
    print(f"Лучшая позиция: {best_position}")
    print(f"Лучшее значение функции: {best_score:.6f}")
    
    # Визуализация для 2D функций
    if len(bounds) == 2:
        # Создание сетки для отображения функции
        x = np.linspace(bounds[0][0], bounds[0][1], 100)
        y = np.linspace(bounds[1][0], bounds[1][1], 100)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                Z[i, j] = rastrigin_function([X[i, j], Y[i, j]])
        
        # Построение графика
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Контурный график функции
        contour = ax.contour(X, Y, Z, levels=50, alpha=0.5, cmap='viridis')
        plt.colorbar(contour, ax=ax, label='Значение функции')
        
        # Траектории частиц
        positions_history = np.array(pso.history['positions'])
        for i in range(num_particles):
            ax.plot(positions_history[:, i, 0], positions_history[:, i, 1], 
                   '.-', alpha=0.3, markersize=2, linewidth=0.5)
        
        # Лучшие позиции на каждой итерации
        global_best_history = np.array(pso.history['global_best'])
        ax.plot(global_best_history[:, 0], global_best_history[:, 1], 
               'ro-', linewidth=2, markersize=4, label='Лучшая позиция')
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title('Метод роя частиц (PSO) - Оптимизация функции Растригина')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # График сходимости
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.plot(pso.history['best_scores'], 'b-', linewidth=2)
        ax2.set_xlabel('Итерация')
        ax2.set_ylabel('Лучшее значение функции')
        ax2.set_title('График сходимости PSO')
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale('log')
        
        plt.tight_layout()
        plt.show()
    
    print("\n" + "=" * 60)
    print("Дополнительные примеры использования:")
    print("=" * 60)
    
    # Оптимизация других функций
    print("\n2. Оптимизация сферической функции:")
    pso_sphere = ParticleSwarmOptimization(
        objective_func=sphere_function,
        bounds=bounds,
        num_particles=30,
        max_iter=50
    )
    best_pos_sphere, best_score_sphere = pso_sphere.optimize(verbose=False)
    print(f"Лучшая позиция: {best_pos_sphere}")
    print(f"Лучшее значение: {best_score_sphere:.6f}")
    print(f"Теоретический минимум: 0.0 в точке (0, 0)")
    
    print("\n3. Оптимизация функции Розенброка (2D):")
    pso_rosen = ParticleSwarmOptimization(
        objective_func=rosenbrock_function,
        bounds=[(-2, 2), (-2, 2)],
        num_particles=40,
        max_iter=80
    )
    best_pos_rosen, best_score_rosen = pso_rosen.optimize(verbose=False)
    print(f"Лучшая позиция: {best_pos_rosen}")
    print(f"Лучшее значение: {best_score_rosen:.6f}")
    print(f"Теоретический минимум: 0.0 в точке (1, 1)")