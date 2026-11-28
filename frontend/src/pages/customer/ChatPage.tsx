import React, { useState, useEffect, useRef } from 'react';
import api from '../../api/client';
import { FoodItem } from '../../types';
import { FoodCard } from '../../components/FoodCard';
import { Send, Bot, User, Sparkles, RefreshCw, ShoppingCart } from 'lucide-react';
import { useAuth } from '../../context/AuthContext';

interface MessageItem {
  id: string;
  sender: 'USER' | 'ASSISTANT';
  text: string;
  referenced_foods?: FoodItem[];
  intent?: string;
  ai_mode?: string;
  time?: string;
}

export const ChatPage: React.FC = () => {
  const { cart, refreshCart } = useAuth();
  const [messages, setMessages] = useState<MessageItem[]>([
    {
      id: 'welcome_1',
      sender: 'ASSISTANT',
      text: 'Xin chào quý khách! Em là SmartFood AI — trợ lý tư vấn ẩm thực thông minh của nhà hàng. Anh/chị có thể hỏi tìm món nước, món khô, món chay, kiểm tra độ cay, ngân sách, hoặc đặt món trực tiếp qua đây nhé!',
      ai_mode: 'LOCAL_NLP_MODE'
    }
  ]);
  const [inputMessage, setInputMessage] = useState('');
  const [loading, setLoading] = useState(false);
  const [conversationUid, setConversationUid] = useState<string>(() => {
    return localStorage.getItem('smartfood_conv_uid') || '';
  });
  const [activeAiMode, setActiveAiMode] = useState<string>('LOCAL_NLP_MODE');
  const chatEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, loading]);

  const sendMessage = async (textToSend?: string) => {
    const text = (textToSend || inputMessage).trim();
    if (!text || loading) return;

    const userMsg: MessageItem = {
      id: 'user_' + Date.now(),
      sender: 'USER',
      text: text,
      time: new Date().toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit' })
    };

    setMessages((prev) => [...prev, userMsg]);
    if (!textToSend) setInputMessage('');
    setLoading(true);

    try {
      const res = await api.post('/chat', {
        message: text,
        conversation_uid: conversationUid || undefined,
      });

      const data = res.data;
      if (data.conversation_uid && !conversationUid) {
        setConversationUid(data.conversation_uid);
        localStorage.setItem('smartfood_conv_uid', data.conversation_uid);
      }
      setActiveAiMode(data.ai_mode);

      const botMsg: MessageItem = {
        id: 'bot_' + Date.now(),
        sender: 'ASSISTANT',
        text: data.message,
        referenced_foods: data.referenced_foods,
        intent: data.detected_intent,
        ai_mode: data.ai_mode,
        time: new Date().toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit' })
      };

      setMessages((prev) => [...prev, botMsg]);
      if (Array.isArray(data.suggested_quick_replies) && data.suggested_quick_replies.length > 0) {
        setQuickPrompts(data.suggested_quick_replies);
      }
      refreshCart();
    } catch (err) {
      console.error(err);
      setMessages((prev) => [
        ...prev,
        {
          id: 'bot_err_' + Date.now(),
          sender: 'ASSISTANT',
          text: 'Dạ hệ thống đang bận xử lý, quý khách vui lòng thử lại sau ít giây nhé!'
        }
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleResetConversation = () => {
    localStorage.removeItem('smartfood_conv_uid');
    setConversationUid('');
    setQuickPrompts(initialQuickPrompts);
    setMessages([
      {
        id: 'welcome_' + Date.now(),
        sender: 'ASSISTANT',
        text: 'Cuộc trò chuyện đã được làm mới. Quý khách cần em tư vấn món gì ạ?',
        ai_mode: activeAiMode
      }
    ]);
  };

  const initialQuickPrompts = [
    'Chưa biết ăn gì, tư vấn giúp',
    'Tìm món nước không cay dưới 60k',
    'Gợi ý combo cho 3 người 200k',
    'Có món chay nào thanh đạm không',
  ];
  const [quickPrompts, setQuickPrompts] = useState<string[]>(initialQuickPrompts);

  return (
    <div className="max-w-5xl mx-auto px-4 py-6 h-[calc(100vh-5rem)] flex flex-col">
      {/* Header Bar */}
      <div className="bg-white rounded-2xl border border-gray-100 p-4 shadow-sm flex items-center justify-between mb-4">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-orange-600 flex items-center justify-center text-white shadow-md shadow-orange-600/20">
            <Bot className="w-5 h-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="font-bold text-gray-900 text-sm">SmartFood AI Assistant</h2>
              <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-green-100 text-green-700 flex items-center gap-1">
                <span className="w-1.5 h-1.5 rounded-full bg-green-500 animate-pulse"></span>
                {activeAiMode === 'LOCAL_NLP_MODE' ? 'Local NLP Engine' : 'LLM + RAG Engine'}
              </span>
            </div>
            <p className="text-xs text-gray-400">Trợ lý hội thoại tư vấn thực đơn & đặt món tự động</p>
          </div>
        </div>

        <button
          onClick={handleResetConversation}
          className="flex items-center gap-1 text-xs text-gray-500 hover:text-orange-600 p-2 rounded-xl hover:bg-orange-50 transition-colors"
          title="Bắt đầu hội thoại mới"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">Hội thoại mới</span>
        </button>
      </div>

      {/* Messages Scroll Area */}
      <div className="flex-1 bg-white rounded-2xl border border-gray-100 shadow-sm p-4 overflow-y-auto space-y-4">
        {messages.map((m) => (
          <div key={m.id} className={`flex gap-3 ${m.sender === 'USER' ? 'justify-end' : 'justify-start'}`}>
            {m.sender === 'ASSISTANT' && (
              <div className="w-8 h-8 rounded-full bg-orange-100 text-orange-600 flex items-center justify-center flex-shrink-0">
                <Bot className="w-4 h-4" />
              </div>
            )}

            <div className={`max-w-[85%] sm:max-w-[75%] space-y-2`}>
              <div
                className={`p-3.5 rounded-2xl text-sm leading-relaxed whitespace-pre-wrap ${
                  m.sender === 'USER'
                    ? 'bg-orange-600 text-white rounded-br-xs'
                    : 'bg-gray-50 text-gray-800 border border-gray-100 rounded-bl-xs'
                }`}
              >
                {m.text}
              </div>

              {/* Food Cards Carousel / Grid inside Chat */}
              {m.referenced_foods && m.referenced_foods.length > 0 && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2">
                  {m.referenced_foods.map((food) => (
                    <FoodCard key={food.id} food={food} />
                  ))}
                </div>
              )}
            </div>

            {m.sender === 'USER' && (
              <div className="w-8 h-8 rounded-full bg-gray-200 text-gray-600 flex items-center justify-center flex-shrink-0">
                <User className="w-4 h-4" />
              </div>
            )}
          </div>
        ))}

        {loading && (
          <div className="flex gap-3 items-center text-xs text-gray-400">
            <div className="w-8 h-8 rounded-full bg-orange-100 text-orange-600 flex items-center justify-center animate-spin">
              <Sparkles className="w-4 h-4" />
            </div>
            <span>SmartFood AI đang suy nghĩ và truy xuất dữ liệu...</span>
          </div>
        )}

        <div ref={chatEndRef} />
      </div>

      {/* Quick Suggestions */}
      <div className="flex items-center gap-2 overflow-x-auto py-2.5 scrollbar-none">
        {quickPrompts.map((prompt, i) => (
          <button
            key={i}
            onClick={() => sendMessage(prompt)}
            className="text-xs bg-white border border-gray-200 text-gray-700 hover:border-orange-500 hover:text-orange-600 px-3 py-1.5 rounded-full whitespace-nowrap transition-colors shadow-2xs"
          >
            {prompt}
          </button>
        ))}
      </div>

      {/* Input Box */}
      <div className="bg-white rounded-2xl border border-gray-200 p-2 shadow-sm flex items-center gap-2">
        <input
          type="text"
          placeholder="Hỏi về món ăn, tìm món nước/khô, ngân sách hoặc đặt món..."
          value={inputMessage}
          onChange={(e) => setInputMessage(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && sendMessage()}
          className="flex-1 px-3 py-2 text-sm focus:outline-none"
        />
        <button
          onClick={() => sendMessage()}
          disabled={!inputMessage.trim() || loading}
          className={`p-2.5 rounded-xl transition-all ${
            inputMessage.trim() && !loading
              ? 'bg-orange-600 text-white hover:bg-orange-700 shadow-md shadow-orange-600/20'
              : 'bg-gray-100 text-gray-400 cursor-not-allowed'
          }`}
        >
          <Send className="w-4 h-4" />
        </button>
      </div>
    </div>
  );
};

