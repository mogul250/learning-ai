from transformers import pipeline

# Create a sentiment analysis pipeline
classifier = pipeline("sentiment-analysis")

# Analyze sent
i= 1
while i:
    try:
        prompt = input("please enter the prompt you wish to classify the sentiment:\t ")
        result = classifier(prompt)
        print(f"The sentiment of your prompt is: {result}")
        i = input("Do you still want to perform more sentiment analytics ?(0 for No and 1 For Yes): ")
        i = int(i)
    except Exception as error:
        print(error)
        
    
print(result)
