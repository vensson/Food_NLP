import React, { useState, useEffect } from 'react';
import api from '../../api/client';
import { BarChart3, Utensils, ShoppingBag, Brain, ToggleLeft, ToggleRight } from 'lucide-react';

export const AdminDashboard: React.FC = () => {
  const [summary, setSummary] = useState<any>(null);
  const [foods, setFoods] = useState<any[]>([]);
  const [orders, setOrders] = useState<any[]>([]);
  const [nlpMetrics, setNlpMetrics] = useState<any>(null);
  const [activeTab, setActiveTab] = useState<'overview' | 'foods' | 'orders' | 'nlp'>('overview');
  const [editingPriceId, setEditingPriceId] = useState<number | null>(null);
  const [editingPriceVal, setEditingPriceVal] = useState<string>('');

  const fetchData = async () => {
    try {
      const [sumRes, foodRes, ordRes, nlpRes] = await Promise.all([
        api.get('/admin/dashboard/summary'),
        api.get('/foods?sort_by=popular'),
        api.get('/admin/orders'),
        api.get('/admin/nlp-evaluation')
      ]);
      setSummary(sumRes.data);
      setFoods(foodRes.data);
      setOrders(ordRes.data);
      setNlpMetrics(nlpRes.data);
    } catch (err) {
      console.error(err);
    }
  };

  useEffect(() => {
    fetchData();
  }, []);

  const handleToggleAvailability = async (foodId: number) => {
    await api.put(`/admin/foods/${foodId}/toggle-availability`);
    fetchData();
  };

  const handleSavePrice = async (foodId: number) => {
    const parsed = parseInt(editingPriceVal, 10);
    if (!parsed || parsed <= 0) return;
    await api.put(`/admin/foods/${foodId}/price?new_price=${parsed}`);
    setEditingPriceId(null);
    fetchData();
  };

  const handleOrderStatusChange = async (orderId: number, status: string) => {
    await api.put(`/admin/orders/${orderId}/status?status=${encodeURIComponent(status)}`);
    fetchData();
  };

  return (
    <div className="max-w-7xl mx-auto px-4 py-8 space-y-8">
      <div className="flex items-center justify-between border-b border-gray-100 pb-4">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Bảng Quản Trị Hệ Thống Nhà Hàng & NLP</h1>
          <p className="text-xs text-gray-500 mt-1">Quản lý thực đơn, đơn hàng, dữ liệu RAG và giám sát mô hình NLP</p>
        </div>

        <div className="flex gap-2">
          <button
            onClick={() => setActiveTab('overview')}
            className={`px-3 py-1.5 rounded-xl text-xs font-semibold ${activeTab === 'overview' ? 'bg-orange-600 text-white' : 'bg-gray-100'}`}
          >
            Tổng quan
          </button>
          <button
            onClick={() => setActiveTab('foods')}
            className={`px-3 py-1.5 rounded-xl text-xs font-semibold ${activeTab === 'foods' ? 'bg-orange-600 text-white' : 'bg-gray-100'}`}
          >
            Món ăn & Giá
          </button>
          <button
            onClick={() => setActiveTab('orders')}
            className={`px-3 py-1.5 rounded-xl text-xs font-semibold ${activeTab === 'orders' ? 'bg-orange-600 text-white' : 'bg-gray-100'}`}
          >
            Đơn hàng ({orders.length})
          </button>
          <button
            onClick={() => setActiveTab('nlp')}
            className={`px-3 py-1.5 rounded-xl text-xs font-semibold ${activeTab === 'nlp' ? 'bg-orange-600 text-white' : 'bg-gray-100'}`}
          >
            Đánh giá NLP
          </button>
        </div>
      </div>

      {activeTab === 'overview' && summary && (
        <div className="space-y-6">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div className="bg-white p-5 rounded-2xl border border-gray-100 shadow-xs">
              <span className="text-xs text-gray-500">Tổng số món</span>
              <div className="text-2xl font-bold text-gray-900 mt-1">{summary.stats.total_foods}</div>
            </div>
            <div className="bg-white p-5 rounded-2xl border border-gray-100 shadow-xs">
              <span className="text-xs text-gray-500">Tổng số đơn</span>
              <div className="text-2xl font-bold text-orange-600 mt-1">{summary.stats.total_orders}</div>
            </div>
            <div className="bg-white p-5 rounded-2xl border border-gray-100 shadow-xs">
              <span className="text-xs text-gray-500">Người dùng</span>
              <div className="text-2xl font-bold text-gray-900 mt-1">{summary.stats.total_users}</div>
            </div>
            <div className="bg-white p-5 rounded-2xl border border-gray-100 shadow-xs">
              <span className="text-xs text-gray-500">Lượt hội thoại bot</span>
              <div className="text-2xl font-bold text-green-600 mt-1">{summary.stats.total_conversations}</div>
            </div>
          </div>

          <div className="bg-white p-6 rounded-2xl border border-gray-100 shadow-xs">
            <h3 className="text-sm font-bold text-gray-900 mb-4">Thống kê ý định người dùng (User Intents)</h3>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
              {summary.intent_distribution.map((it: any) => (
                <div key={it.intent} className="bg-gray-50 p-3 rounded-xl flex justify-between text-xs">
                  <span className="font-semibold text-gray-700">{it.intent}</span>
                  <span className="text-orange-600 font-bold">{it.count}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {activeTab === 'foods' && (
        <div className="bg-white rounded-2xl border border-gray-100 shadow-xs overflow-hidden">
          <table className="w-full text-left text-xs text-gray-600">
            <thead className="bg-gray-50 text-gray-500 font-bold border-b border-gray-100">
              <tr>
                <th className="p-3.5">Món ăn</th>
                <th className="p-3.5">Danh mục</th>
                <th className="p-3.5">Giá niêm yết</th>
                <th className="p-3.5">Độ cay</th>
                <th className="p-3.5">Trạng thái</th>
                <th className="p-3.5">Hành động</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100">
              {foods.map((f) => (
                <tr key={f.id} className="hover:bg-gray-50/50">
                  <td className="p-3.5 font-bold text-gray-900 flex items-center gap-2">
                    <img src={f.image_url} alt="" className="w-8 h-8 rounded-lg object-cover" />
                    {f.name}
                  </td>
                  <td className="p-3.5">{f.category_name}</td>
                  <td className="p-3.5 font-bold text-orange-600">
                    {editingPriceId === f.id ? (
                      <div className="flex items-center gap-1.5">
                        <input
                          type="number"
                          value={editingPriceVal}
                          onChange={(e) => setEditingPriceVal(e.target.value)}
                          className="w-24 px-2 py-1 border border-orange-300 rounded-lg text-xs text-gray-900"
                        />
                        <button
                          onClick={() => handleSavePrice(f.id)}
                          className="px-2 py-1 bg-orange-600 text-white rounded-lg text-[11px]"
                        >
                          Lưu
                        </button>
                        <button
                          onClick={() => setEditingPriceId(null)}
                          className="px-2 py-1 bg-gray-100 text-gray-600 rounded-lg text-[11px]"
                        >
                          Hủy
                        </button>
                      </div>
                    ) : (
                      <span>{f.price.toLocaleString('vi-VN')} đ</span>
                    )}
                  </td>
                  <td className="p-3.5">{f.spicy_level_name || 'Không cay'}</td>
                  <td className="p-3.5">
                    <span className={`px-2 py-0.5 rounded-full font-bold text-[10px] ${f.is_available ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-700'}`}>
                      {f.is_available ? 'Còn hàng' : 'Tạm hết'}
                    </span>
                  </td>
                  <td className="p-3.5 space-x-3">
                    <button
                      onClick={() => handleToggleAvailability(f.id)}
                      className="text-xs text-gray-600 hover:text-orange-600 font-semibold"
                    >
                      Đổi trạng thái
                    </button>
                    <button
                      onClick={() => {
                        setEditingPriceId(f.id);
                        setEditingPriceVal(String(f.price));
                      }}
                      className="text-xs text-blue-600 hover:text-blue-700 font-semibold"
                    >
                      Sửa giá
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {activeTab === 'orders' && (
        <div className="bg-white rounded-2xl border border-gray-100 shadow-xs overflow-hidden">
          {orders.length === 0 ? (
            <div className="p-10 text-center text-sm text-gray-400">Chưa có đơn hàng nào.</div>
          ) : (
            <table className="w-full text-left text-xs text-gray-600">
              <thead className="bg-gray-50 text-gray-500 font-bold border-b border-gray-100">
                <tr>
                  <th className="p-3.5">Mã đơn</th>
                  <th className="p-3.5">Khách hàng</th>
                  <th className="p-3.5">Món ăn</th>
                  <th className="p-3.5">Tổng tiền</th>
                  <th className="p-3.5">Trạng thái</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-100">
                {orders.map((o) => (
                  <tr key={o.id} className="hover:bg-gray-50/50">
                    <td className="p-3.5 font-bold text-gray-900">#{o.order_code}</td>
                    <td className="p-3.5">
                      <div className="font-semibold text-gray-900">{o.recipient_name}</div>
                      <div className="text-[11px] text-gray-400">{o.recipient_phone} • {o.delivery_address}</div>
                    </td>
                    <td className="p-3.5">
                      <div className="space-y-0.5">
                        {o.items?.map((it: any, idx: number) => (
                          <div key={idx}>{it.quantity}x {it.name}</div>
                        ))}
                      </div>
                    </td>
                    <td className="p-3.5 font-bold text-orange-600">{o.total_amount.toLocaleString('vi-VN')} đ</td>
                    <td className="p-3.5">
                      <select
                        value={o.status}
                        onChange={(e) => handleOrderStatusChange(o.id, e.target.value)}
                        className="bg-gray-50 border border-gray-200 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-gray-700"
                      >
                        <option value="PENDING">PENDING</option>
                        <option value="CONFIRMED">CONFIRMED</option>
                        <option value="PREPARING">PREPARING</option>
                        <option value="DELIVERING">DELIVERING</option>
                        <option value="COMPLETED">COMPLETED</option>
                        <option value="CANCELLED">CANCELLED</option>
                      </select>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {activeTab === 'nlp' && nlpMetrics && (
        <div className="bg-white p-6 rounded-2xl border border-gray-100 shadow-xs space-y-6">
          <div>
            <h3 className="text-base font-bold text-gray-900">Báo cáo đánh giá mô hình NLP thực tế</h3>
            <p className="text-xs text-gray-500 mt-1">Kết quả đo lường trực tiếp trên tập kiểm thử độc lập (test set) bằng scikit-learn</p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="bg-gray-50 p-5 rounded-2xl border border-gray-100 space-y-3">
              <h4 className="font-bold text-sm text-gray-900">1. Baseline Linear SVM (Modified Huber)</h4>
              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between">
                  <span>Accuracy:</span>
                  <span className="font-bold text-green-600">{((nlpMetrics.baseline_svm?.accuracy || 0) * 100).toFixed(2)}%</span>
                </div>
                <div className="flex justify-between">
                  <span>Macro Precision:</span>
                  <span className="font-bold">{nlpMetrics.baseline_svm?.macro_precision}</span>
                </div>
                <div className="flex justify-between">
                  <span>Macro Recall:</span>
                  <span className="font-bold">{nlpMetrics.baseline_svm?.macro_recall}</span>
                </div>
                <div className="flex justify-between">
                  <span>Macro F1-Score:</span>
                  <span className="font-bold text-orange-600">{nlpMetrics.baseline_svm?.macro_f1}</span>
                </div>
              </div>
            </div>

            <div className="bg-gray-50 p-5 rounded-2xl border border-gray-100 space-y-3">
              <h4 className="font-bold text-sm text-gray-900">2. Baseline Logistic Regression</h4>
              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between">
                  <span>Accuracy:</span>
                  <span className="font-bold text-green-600">{((nlpMetrics.baseline_logreg?.accuracy || 0) * 100).toFixed(2)}%</span>
                </div>
                <div className="flex justify-between">
                  <span>Macro Precision:</span>
                  <span className="font-bold">{nlpMetrics.baseline_logreg?.macro_precision}</span>
                </div>
                <div className="flex justify-between">
                  <span>Macro Recall:</span>
                  <span className="font-bold">{nlpMetrics.baseline_logreg?.macro_recall}</span>
                </div>
                <div className="flex justify-between">
                  <span>Macro F1-Score:</span>
                  <span className="font-bold text-orange-600">{nlpMetrics.baseline_logreg?.macro_f1}</span>
                </div>
              </div>
            </div>

            <div className="bg-gray-50 p-5 rounded-2xl border border-gray-100 space-y-3">
              <h4 className="font-bold text-sm text-gray-900">3. Entity Extraction (Hybrid NER)</h4>
              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between">
                  <span>Precision:</span>
                  <span className="font-bold">{nlpMetrics.entity_extraction?.precision}</span>
                </div>
                <div className="flex justify-between">
                  <span>Recall:</span>
                  <span className="font-bold text-green-600">{((nlpMetrics.entity_extraction?.recall || 0) * 100).toFixed(2)}%</span>
                </div>
                <div className="flex justify-between">
                  <span>F1-Score:</span>
                  <span className="font-bold text-orange-600">{nlpMetrics.entity_extraction?.f1}</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

