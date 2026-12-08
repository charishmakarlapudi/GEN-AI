from abc import ABC,abstractmethod
class LLMProvider(ABC) :
    @abstractmethod
    def generate_response(self,Prompt:str)->str:
        pass