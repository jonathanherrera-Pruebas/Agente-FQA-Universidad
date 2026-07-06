from rag import crear_agente

def main():

    print("=" * 50)
    print("AGENTE FAQ UNIVERSIDAD")
    print("Escribe 'salir' para terminar.")
    print("=" * 50)

    agente = crear_agente()

    while True:

        pregunta = input("\nPregunta: ")

        if pregunta.lower() == "salir":
            print("Hasta luego.")
            break

        respuesta = agente.invoke(
            {
                "input": pregunta
            }
        )

        print("\nRespuesta:\n")

        print(respuesta["answer"])


if __name__ == "__main__":
    main()