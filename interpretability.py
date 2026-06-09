import numpy as np

def integrated_gradients(model, x_real, baseline=None, steps=50):
    """
    Calcula os Gradientes Integrados para uma única entrada.
    
    Parâmetros:
    model: Objeto da classe NeuralNetwork treinado.
    x_real: Array (n_features, 1) com os dados da paciente a ser analisada.
    baseline: Array (n_features, 1) com o ponto de partida (zeros por padrão).
    steps: Número de passos de interpolação.
    """
    if baseline is None:
        baseline = np.zeros_like(x_real)
        
    alphas = np.linspace(0.0, 1.0, steps)

    gradientes_acumulados = []
    
    z_real = model.predict(x_real)
    classe_predita = np.argmax(z_real, axis=0)[0]
    
    y_target_oh = np.zeros((model.layers[-1].weights.shape[0], 1))
    y_target_oh[classe_predita, 0] = 1.0
    
    for alpha in alphas:
        
        x_step = baseline + alpha * (x_real - baseline)
        
        z_step = model.predict(x_step)

        _ = model.loss_activation.forward(z_step, y_target_oh)
        
        gradiente_atual = model.loss_activation.backward(z_step, y_target_oh)
        
        for layer in reversed(model.layers):
            gradiente_atual = layer.backward(gradiente_atual)
            
        gradientes_acumulados.append(gradiente_atual)
        
    gradientes_acumulados = np.array(gradientes_acumulados) # Formato: (steps, n_features, 1)
    gradiente_medio = np.mean(gradientes_acumulados, axis=0) # Média ao longo dos steps
    

    ig_scores = (x_real - baseline) * gradiente_medio
    
    return ig_scores # Array (n_features, 1) 